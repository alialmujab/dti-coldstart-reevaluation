"""
tune.py -- equal-budget hyperparameter tuning (design.md section 6).

Protocol, implemented literally:
  * Optuna TPE sampler, fixed sampler seed 20261205                 (config.yaml)
  * B = 12 trials per cell, IDENTICAL for every setting, no exceptions
  * a cell is (dataset x regime x setting): tuning is REPEATED PER SPLIT REGIME,
    because the optimal capacity/regularisation under cold-start genuinely differs
    from the random-split optimum
  * fold 1 only; the objective is the VALIDATION MSE of fold 1; the test subset is
    never touched during tuning
  * trial cost cap: 25 % of the maximum epoch budget, early-stopping patience 5; on
    KIBA every trial runs on a FIXED 40 % stratified subsample of the training
    subset -- the same subsample for every setting
  * the winning configuration is frozen and reused unchanged for folds 2-5
  * the full study (all 12 trials) is saved to runs/hpo/<cell>/study.db and the
    selection to results/hpo_selected.json

Structurally matched search spaces (four hyperparameters per setting, one from each
of the same four logical categories) live next to each model: see
models/deepdta.py, models/graphdta.py, models/mlp.py and models/baselines.py.

Note on cell count: design 9.2 quotes "6 settings x 2 datasets x 3 regimes = 432
trials". With C1b (researcher decision 4) there are SEVEN tunable settings, i.e.
42 cells / 504 trials; the two extra cells per dataset-regime are Random Forests and
therefore CPU-only, so the GPU budget of design 9.2 is unchanged.

CLI:
    python tune.py                             # every cell, resumable
    python tune.py --datasets davis --regimes random --settings M3_mlp
    python tune.py --quick                     # 2 trials, 1 epoch -- smoke test only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, write_json

import data as datamod
import train as trainmod
from models import NEURAL_SETTINGS, TREE_SETTINGS
from models.baselines import fit_forest, rf_search_space
from models.deepdta import DeepDTA
from models.graphdta import GraphDTA
from models.mlp import FeatureMLP

TUNABLE = list(NEURAL_SETTINGS) + list(TREE_SETTINGS)


def search_space(setting: str, trial, dataset: str) -> dict:
    if setting == "M1_deepdta":
        return DeepDTA.search_space(trial, dataset)
    if setting == "M2_graphdta":
        return GraphDTA.search_space(trial, dataset)
    if setting in ("M3_mlp", "C2_ligand_only", "C3_target_only"):
        return FeatureMLP.search_space(trial, dataset, setting)
    if setting in TREE_SETTINGS:
        return rf_search_space(trial, dataset)
    raise KeyError(setting)


def kiba_train_subsample(bundle, train_idx: np.ndarray) -> np.ndarray:
    """design 6: a fixed 40 % stratified subsample of the training subset, the SAME
    one for every setting (it depends only on the dataset, the fold and the seed)."""
    frac = float(CFG["tuning"]["kiba_train_subsample"])
    seed = int(CFG["tuning"]["subsample_seed"])
    y = bundle.y[train_idx].astype(np.float64)
    nb = int(CFG["splits"]["n_strat_bins"])
    qs = np.unique(np.quantile(y, np.linspace(0, 1, nb + 1)[1:-1]))
    bins = np.digitize(y, qs, right=True)
    rng = np.random.default_rng(seed)
    keep = []
    for b in np.unique(bins):
        pool = train_idx[bins == b]
        k = max(1, int(round(frac * pool.size)))
        keep.append(rng.choice(pool, size=k, replace=False))
    return np.sort(np.concatenate(keep))


def tune_cell(
    dataset: str, regime: str, setting: str, quick: bool = False,
    splits_dir: Path | None = None, processed_dir: Path | None = None,
    hpo_root: Path | None = None,
) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n_trials = 2 if quick else int(CFG["tuning"]["n_trials"])
    cell = f"{dataset}_{regime}_{setting}"
    out_dir = (hpo_root or (repo_path("runs") / "hpo")) / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    log = utils.get_logger(f"hpo.{cell}", out_dir / "hpo.log")

    bundle = datamod.load_bundle(dataset, processed_dir)
    # "fold 1 only" in design 6 == the FIRST fold of the manifest, which data_splits.py
    # numbers from zero
    first_fold = datamod.fold_ids(dataset, regime, splits_dir)[0]
    fold = datamod.load_fold(dataset, regime, first_fold, splits_dir)
    datamod.assert_fold_is_leak_free(bundle, fold)
    enc = datamod.prepare_fold_features(
        bundle, fold, need_graphs=(setting == "M2_graphdta"), log=log
    )

    train_idx = fold.train
    sub_info = {"subsampled": False, "n_train_used": int(train_idx.size)}
    # design 6.4 E4 (revision 4): the KIBA trial subsample is cancelled (1.0), because
    # selecting on a different training-set size than the final run uses is a wrong
    # objective, not a cheaper one.
    if dataset == "kiba" and float(CFG["tuning"]["kiba_train_subsample"]) < 1.0:
        train_idx = kiba_train_subsample(bundle, fold.train)
        sub_info = {"subsampled": True, "fraction": CFG["tuning"]["kiba_train_subsample"],
                    "seed": CFG["tuning"]["subsample_seed"],
                    "n_train_used": int(train_idx.size),
                    "n_train_full": int(fold.train.size)}
    if quick:
        rng = np.random.default_rng(0)
        train_idx = np.sort(rng.choice(train_idx, size=min(1000, train_idx.size),
                                       replace=False))

    # a shallow copy of the fold whose `train` is the (possibly subsampled) index set;
    # `val` is untouched -- the objective is fold-1 validation MSE
    from copy import copy

    tfold = copy(fold)
    tfold.train = train_idx

    max_ep = max(1, int(round(float(CFG["tuning"]["epoch_fraction"])
                              * int(CFG["training"]["max_epochs"]))))
    patience = int(CFG["tuning"]["patience"])
    min_ep = int(CFG["training"].get("min_epochs_before_early_stop", 0))
    if quick:
        max_ep, patience, min_ep = 1, 1, 0
    y_val = bundle.y[fold.val].astype(np.float64)
    epochs_consumed = {"total": 0}

    def objective(trial) -> float:
        params = search_space(setting, trial, dataset)
        seed = utils.seed_for(first_fold, setting) + 10_000 + trial.number
        utils.set_seed(seed)
        if setting in NEURAL_SETTINGS:
            rows: list[dict] = []

            def report(ep: int, val_mse: float) -> None:
                # design 6.4: ASHA prunes only trials already losing to their peers at
                # the same epoch count, and never before `min_resource` epochs, so the
                # epoch-1 pathology cannot drive a pruning decision.
                trial.report(float(val_mse), step=ep)
                if trial.should_prune():
                    epochs_consumed["total"] += ep
                    raise optuna.TrialPruned()

            res = trainmod.train_neural(setting, enc, tfold, params, seed, False, log,
                                        rows, max_epochs=max_ep, patience=patience,
                                        min_epochs=min_ep, report_cb=report)
            epochs_consumed["total"] += int(res["cost"]["epochs_run"])
            return float(res["cost"]["best_val_mse"])
        view = "ecfp" if setting == "C1a_rf_ecfp" else "ecfp_aac"
        Xtr = datamod.pair_feature_matrix(enc, tfold.train, view).astype(np.float32)
        model, _ = fit_forest(Xtr, bundle.y[tfold.train].astype(np.float64), params, seed)
        Xva = datamod.pair_feature_matrix(enc, fold.val, view).astype(np.float32)
        return float(np.mean((model.predict(Xva) - y_val) ** 2))

    storage = f"sqlite:///{(out_dir / 'study.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=int(CFG["tuning"]["sampler_seed"]))
    pcfg = CFG["tuning"].get("pruner") or {}
    if str(pcfg.get("name", "")).lower() == "asha":
        pruner = optuna.pruners.SuccessiveHalvingPruner(
            min_resource=int(pcfg.get("min_resource", 30)),
            reduction_factor=int(pcfg.get("reduction_factor", 3)))
    else:
        pruner = optuna.pruners.NopPruner()
    # the SQLite study is a shared file: a second process touching the same cell would
    # corrupt it, so creation/resumption is serialised by a lock (cells themselves are
    # independent, so different cells never contend)
    with utils.file_lock(out_dir / "study.db"):
        study = optuna.create_study(
            study_name=cell, direction="minimize", sampler=sampler, pruner=pruner,
            storage=storage, load_if_exists=True,
        )
    # resumption counts SPENT trials (complete + pruned), for the same reason the
    # budget does: otherwise a resumed cell would re-spend the pruned trials
    done = len([t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE,
                               optuna.trial.TrialState.PRUNED)])
    todo = max(0, n_trials - done)
    log.info("cell %s: %d/%d trials spent, running %d more", cell, done, n_trials, todo)
    if todo:
        study.optimize(objective, n_trials=todo, gc_after_trial=True)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    # design 6.4 item 1 + item 4 (revision 4): the budget is EQUAL TRIAL COUNT under an
    # equal per-trial allowance. A pruned trial IS a spent trial -- ASHA stopped it
    # because it was already losing to its peers at the same epoch count -- so it
    # counts toward B. Counting only COMPLETE trials (the pre-pruning definition)
    # would mark every properly pruned cell as budget_equal=false and make
    # run_all.resolve_params abort on the entire grid.
    n_spent = len(complete) + len(pruned)
    if n_spent < n_trials:
        log.warning("cell %s has only %d/%d spent trials (%d complete + %d pruned) "
                    "-- NOT silently accepted", cell, n_spent, n_trials,
                    len(complete), len(pruned))
    best = study.best_trial
    result = {
        "cell": cell, "dataset": dataset, "regime": regime, "setting": setting,
        "n_trials_target": n_trials,
        "n_trials_complete": len(complete),
        "n_trials_spent": n_spent,
        "budget_equal": n_spent == n_trials,
        "budget_equal_definition": "complete + pruned == B (design 6.4 items 1 and 4: "
                                   "a pruned trial is a spent trial under an equal "
                                   "per-trial allowance)",
        "best_value_val_mse": float(best.value),
        "best_params": dict(best.params),
        "trials": [{"number": t.number, "value": t.value, "params": t.params,
                    "state": str(t.state)} for t in study.trials],
        "tuning_data": sub_info,
        "max_epochs_per_trial": max_ep,
        "patience": patience,
        "min_epochs_before_early_stop": min_ep,
        "pruner": pcfg,
        # design 6.4 item 4: the Methods must publish trials completed, trials pruned
        # and epochs consumed per cell, so a reviewer can verify that no setting
        # received a larger ALLOWANCE even though consumed epochs differ
        "n_trials_pruned": len(pruned),
        "n_trials_failed": len([t for t in study.trials
                                if t.state == optuna.trial.TrialState.FAIL]),
        "epochs_consumed_this_invocation": int(epochs_consumed["total"]),
        "storage": storage,
        "design_ref": "design.md 6, 6.4, 6.5 (revision 4)",
        "quick_mode": bool(quick),
    }
    write_json(out_dir / "selected.json", result)
    log.info("cell %s best val MSE %.5f with %s", cell, best.value, best.params)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Equal-budget HPO (design 6).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--regimes", nargs="+", default=CFG["runtime"]["regimes"])
    ap.add_argument("--settings", nargs="+", default=TUNABLE)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-short", action="store_true",
                    help="accept cells with fewer than B completed trials (design 6 "
                         "equal-budget guarantee is then NOT satisfied)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--hpo-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/hpo_selected.json")
    a = ap.parse_args(argv)

    utils.require_clean_repo(a.allow_dirty)
    datamod.verify_manifest_checksums(a.splits_dir)
    log = utils.get_logger("tune")
    selected: dict[str, dict] = {}
    out_path = a.out or (repo_path("results") / "hpo_selected.json")
    if out_path.is_file():
        selected = utils.read_json(out_path)

    for ds in a.datasets:
        for regime in a.regimes:
            for setting in a.settings:
                res = tune_cell(ds, regime, setting, quick=a.quick,
                                splits_dir=a.splits_dir,
                                processed_dir=a.processed_dir, hpo_root=a.hpo_root)
                selected[res["cell"]] = {k: v for k, v in res.items() if k != "trials"}
                write_json(out_path, selected)

    # audit MAJOR-10: nothing used to read `budget_equal`, so a cell that crashed on
    # trial 7 would silently compete against 12-trial cells -- the asymmetry design 6
    # calls "not merely untidy but fatal".
    short = {c: (v.get("n_trials_complete"), v.get("n_trials_target"))
             for c, v in selected.items() if v.get("budget_equal") is False}
    if short and not a.allow_short:
        raise SystemExit(
            "ABORT: these HPO cells did not complete the equal budget "
            f"B = {CFG['tuning']['n_trials']}: {short}\n"
            "Re-run tune.py (the Optuna studies are resumable, so only the missing "
            "trials are executed), or pass --allow-short to accept the asymmetry "
            "explicitly -- note that run_all.py will then still refuse the cells "
            "unless --allow-untuned is also given.")
    log.info("HPO selection written to %s (%d cells, %d short)", out_path,
             len(selected), len(short))
    return 0


if __name__ == "__main__":
    sys.exit(main())
