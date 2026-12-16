"""
calibrate_r6.py -- the R6 calibration replication (design.md 10, risk R6; hand-off 10).

Risk R6: "our re-implementations are simply weaker than the originals, making any
'collapse' claim unsafe". The pre-planned mitigation is to train M1 and M2 ONCE per
dataset on the DeepDTA release's OWN published fold files and print the result beside
the literature values of design 11.1 -- in the paper, not only the supplement.

What the published files contain (verified by data_prep.py, see
experiment/data/verification.json -> published_folds):
    folds/test_fold_setting1.txt   Davis 5,010 / KIBA 19,709 pair indices
    folds/train_fold_setting1.txt  5 training folds of equal size
    the indices are 0..n_obs-1 in the canonical DeepDTA pair order, which
    data_prep.py preserved as `pair_id`, and they cover every observed pair exactly once.

Protocol used here, stated explicitly because the release does not prescribe one:
    train = the union of published training folds 1-4
    val   = published training fold 5          (needed for early stopping; the
                                                original used a CV over these folds)
    test  = the published test fold
This is a deliberate, documented reading of "five of them for training and the
remaining one for testing": we spend one of the five training folds on model
selection rather than selecting on the test fold. The paper must say so.

Hyperparameters: the published centres (DeepDTA 32 filters / width 4; GraphDTA GIN
depth 5), NOT our tuned values -- this run is a calibration against the original
papers, not a tuned result.

THE EPOCH BUDGET (design 10.2 item 4, revision 8, J1)
    All four R6 runs are trained on a FIXED budget of `r6.max_epochs = 150` epochs with
    validation-based early stopping DISABLED (`training.early_stopping_patience` and
    the design 6.5 floor inoperative), keeping the best-validation checkpoint rule
    exactly as before. Reason: as executed the block was compliant with every clause of
    the protocol and still useless -- KIBA `M2_graphdta` stopped at epoch 38 having
    selected epoch 23 with its training loss still falling, against 94-121 epochs (best
    79-106) for the same architecture on our own KIBA random folds -- so it could not
    discriminate "our re-implementation is weak" from "this run stopped early", the only
    question risk R6 asks. The change carries NO FREE PARAMETER (design 10.2 item 5,
    as replaced in revision 8a, K1): `r6.max_epochs = 150` is the budget design 6.4
    fixed for every setting on 2026-12-08 and the checkpoint rule is unchanged, so
    there is no quantity that could have been chosen to suit a number -- a property of
    the rule rather than of the hardware. It is applied to ALL FOUR runs including the
    three that converged, and touches nothing pre-registered. The earlier "weakly
    dominant in convergence / strictly longer trajectory" leg is WITHDRAWN as
    measured-false (revision 8a, K1; see design 10.2 item 5, 9.6 and 10.3) and may not
    be restated: `cudnn.benchmark = True` means two invocations of one cell are not one
    trajectory.
    The four patience-stopped runs STAY on disk and are printed beside the new ones
    (item 5); `aggregate.training_budget_mode` keeps them from evicting each other.
    The override is refused by `train.run_one` for every regime but `published6`.

    `--use-hpo` (design 10.2 item 2) imports hyperparameters selected on validation
    pairs that OVERLAP the published test fold, so it may not produce a published
    calibration figure. It is kept as a debugging switch and now requires the explicit
    `--supplement-tuned-replication` acknowledgement; its output is written to a
    separate, labelled supplement file and never to results/r6_calibration.json.

CLI:
    python calibrate_r6.py --build-manifest      # write <ds>_published6.json once
    python calibrate_r6.py                       # build if needed, then run M1 + M2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, sha256_file, write_json

import data as datamod
import train as trainmod

SETTINGS = ["M1_deepdta", "M2_graphdta"]
# design 10.2 item 4: the regime name is the single place `train.run_one` allows the
# fixed-epoch budget for, and it is read from config.yaml by both modules
R6_REGIME = str((CFG.get("r6") or {}).get("regime", "published6"))


def _previous_runs(run_root: Path | None, exclude: set[str]) -> list[dict]:
    """The R6 runs already on disk, so both figure sets print side by side.

    design 10.2 item 5 applies § 8.5.3's honest-reporting rule to a ROW: the
    patience-stopped runs are neither deleted nor overwritten, so they are read back
    from `runs/` here (directly, not through `aggregate.collect_runs`, which keeps one
    run per cell) and carried in the artefact beside the fixed-budget figures.
    """
    root = Path(run_root or repo_path("runs"))
    out = []
    for mpath in sorted(root.glob("*/metrics.json")):
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("regime") != R6_REGIME or meta.get("run_id") in exclude:
            continue
        if "_QUICK" in mpath.parent.name:
            continue
        cost = meta.get("cost") or {}
        g = ((meta.get("metrics") or {}).get("test") or {}).get("global") or {}
        out.append({
            "dataset": meta.get("dataset"), "setting": meta.get("setting"),
            "run_id": meta.get("run_id"),
            "mse": g.get("mse"), "ci": g.get("ci"), "rm2": g.get("rm2"),
            "pearson": g.get("pearson"), "spearman": g.get("spearman"),
            "kendall_tau_b": g.get("kendall_tau_b"),
            "params": meta.get("params"),
            "params_source": meta.get("params_source"),
            "training_budget_mode": (meta.get("training_budget_mode")
                                     or cost.get("training_budget_mode")
                                     or "early_stopping"),
            "max_epochs": cost.get("max_epochs"),
            "patience": cost.get("patience"),
            "epochs_run": cost.get("epochs_run"),
            "best_epoch": cost.get("best_epoch"),
            "train_mse_still_falling": cost.get("train_mse_still_falling"),
        })
    return out


def fold_files(dataset: str, datasets_root: Path) -> tuple[Path, Path]:
    d = datasets_root / dataset / "deepdta" / "folds"
    return d / "train_fold_setting1.txt", d / "test_fold_setting1.txt"


def build_manifest(dataset: str, datasets_root: Path, splits_dir: Path,
                   processed_dir: Path | None = None) -> Path:
    train_p, test_p = fold_files(dataset, datasets_root)
    for p in (train_p, test_p):
        if not p.is_file():
            raise FileNotFoundError(f"published fold file missing: {p}")
    train_folds = json.loads(train_p.read_text())
    test_idx = json.loads(test_p.read_text())
    bundle = datamod.load_bundle(dataset, processed_dir)

    all_idx = sorted([i for f in train_folds for i in f] + list(test_idx))
    if all_idx != list(range(bundle.n_pairs)):
        raise SystemExit(
            f"ABORT: published folds of {dataset} do not cover 0..{bundle.n_pairs - 1} "
            "exactly -- the processed pair order does not match the release "
            "(design 10/R2: a version mismatch invalidates comparability)."
        )
    train = np.sort(np.asarray([i for f in train_folds[:4] for i in f], dtype=np.int64))
    val = np.sort(np.asarray(train_folds[4], dtype=np.int64))
    test = np.sort(np.asarray(test_idx, dtype=np.int64))
    assert not (set(train) & set(val)) and not (set(train) & set(test)) \
        and not (set(val) & set(test))

    man = {
        "dataset": dataset,
        "regime": "published6",
        "k": 1,
        "unit": "pair (as published by the DeepDTA release)",
        "group_column": None,
        "n_pairs_total": bundle.n_pairs,
        "source_files": {
            str(train_p): sha256_file(train_p),
            str(test_p): sha256_file(test_p),
        },
        "protocol_note": "train = published training folds 1-4; val = training fold 5; "
                         "test = the published test fold (see calibrate_r6.py docstring)",
        "created": datetime.now().isoformat(timespec="seconds"),
        "code_commit": utils.git_commit(),
        "design_ref": "design.md 10 risk R6",
        "folds": [{
            "fold": 0,
            "train_pairs": train.tolist(),
            "val_pairs": val.tolist(),
            "test_pairs": test.tolist(),
            "n_pairs": {"train": int(train.size), "val": int(val.size),
                        "test": int(test.size)},
            "achieved_pair_pct": {
                "train": round(100.0 * train.size / bundle.n_pairs, 3),
                "val": round(100.0 * val.size / bundle.n_pairs, 3),
                "test": round(100.0 * test.size / bundle.n_pairs, 3),
            },
        }],
    }
    out = Path(splits_dir) / f"{dataset}_published6.json"
    write_json(out, man)
    # own checksum file: this manifest lives in data/splits_r6/, NOT in data/splits/,
    # so the curator's MANIFEST.sha256 remains the single authority for the main grid
    lines = [f"{sha256_file(p)}  {p.name}"
             for p in sorted(Path(splits_dir).glob("*.json"))]
    (Path(splits_dir) / "MANIFEST.sha256").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R6 calibration replication (design 10).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--datasets-root", type=Path,
                    default=Path(CFG["paths"]["datasets_root"]))
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--build-manifest", action="store_true",
                    help="only build the published6 manifests and exit")
    ap.add_argument("--use-hpo", action="store_true",
                    help="DEBUG ONLY (design 10.2 item 2): the tuned params instead of "
                         "the published centres. Selection leaks into the published "
                         "test fold, so this may not produce a published calibration "
                         "figure; requires --supplement-tuned-replication")
    ap.add_argument("--supplement-tuned-replication", action="store_true",
                    help="acknowledge that --use-hpo produces a TUNED REPLICATION for "
                         "the supplement, not a calibration figure")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)

    log = utils.get_logger("r6")
    # ---- design 10.2 item 4: the ruling is a protocol clause, not a switch
    r6cfg = CFG.get("r6") or {}
    fixed_budget = bool(r6cfg.get("fixed_epoch_budget"))
    if not fixed_budget:
        raise SystemExit(
            "ABORT: config.yaml r6.fixed_epoch_budget is not true. design 10.2 item 4 "
            "rules that all four R6 runs are trained on the full "
            f"{r6cfg.get('max_epochs')}-epoch budget with early stopping disabled; a "
            "patience-stopped R6 figure cannot discriminate a weak re-implementation "
            "from an unconverged run (the defect that ruling answers) and may not be "
            "published. The four existing patience-stopped runs remain on disk and are "
            "printed beside the new ones instead of being regenerated.")
    # ---- design 10.2 item 2: --use-hpo may not produce a published figure
    if a.use_hpo and not a.supplement_tuned_replication:
        raise SystemExit(
            "ABORT: --use-hpo selects hyperparameters on the validation fold of our own "
            "random split, which OVERLAPS the publishers' test fold (design 10.2 item "
            "2): a selection leak into the one row the paper calls comparable to the "
            "literature. It is a debugging switch and is forbidden for any published R6 "
            "figure. Pass --supplement-tuned-replication as well to produce a labelled "
            "TUNED REPLICATION for the supplement.")
    if a.use_hpo:
        log.warning("design 10.2 item 2: --use-hpo -> this is a TUNED REPLICATION for "
                    "the supplement, NOT a calibration figure; it will not be written "
                    "to results/r6_calibration.json")
    splits_dir = Path(a.splits_dir or repo_path("splits_r6"))
    splits_dir.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        p = splits_dir / f"{ds}_published6.json"
        if not p.is_file():
            p = build_manifest(ds, a.datasets_root, splits_dir, a.processed_dir)
            log.info("built %s", p)
    if a.build_manifest:
        return 0

    hpo = None
    if a.use_hpo:
        sel = repo_path("results") / "hpo_selected.json"
        hpo = utils.read_json(sel) if sel.is_file() else None

    results = []
    for ds in a.datasets:
        for setting in a.settings:
            params = None
            if hpo:
                cell = f"{ds}_random_{setting}"
                params = hpo.get(cell, {}).get("best_params")
            res = trainmod.run_one(ds, R6_REGIME, 0, setting, params=params,
                                   quick=a.quick, allow_dirty=a.allow_dirty,
                                   run_root=a.run_root, splits_dir=splits_dir,
                                   processed_dir=a.processed_dir, tag="R6",
                                   fixed_epoch_budget=fixed_budget)
            g = res["metrics"]["test"]["global"]
            cost = res.get("cost") or {}
            results.append({
                "dataset": ds, "setting": setting, "run_id": res["run_id"],
                "mse": g["mse"], "ci": g["ci"], "rm2": g["rm2"],
                "pearson": g["pearson"], "spearman": g["spearman"],
                "kendall_tau_b": g["kendall_tau_b"],
                "params": params or trainmod.default_params(setting),
                # design 10.2 item 4: best_epoch and epochs_run go in the SAME table
                "training_budget_mode": ("fixed_epoch_budget" if fixed_budget
                                         else "early_stopping"),
                "max_epochs": cost.get("max_epochs"),
                "epochs_run": cost.get("epochs_run"),
                "best_epoch": cost.get("best_epoch"),
                "early_stopping_disabled": cost.get("early_stopping_disabled"),
                "train_mse_still_falling": cost.get("train_mse_still_falling"),
            })
            log.info("R6 %s %s: MSE %.4f CI %.4f rm2 %.4f (epochs_run %s, best_epoch "
                     "%s)", ds, setting, g["mse"], g["ci"], g["rm2"],
                     cost.get("epochs_run"), cost.get("best_epoch"))

    # design 10.2 item 2: a tuned replication is NOT a calibration and never overwrites
    # the calibration artefact
    if a.use_hpo:
        out = repo_path("results") / "r6_tuned_replication_supplement.json"
        write_json(out, {
            "design_ref": "design.md 10.2 item 2",
            "publication_status": "SUPPLEMENT ONLY -- a tuned replication, not a "
                                  "calibration. The hyperparameters were selected on "
                                  "validation pairs that overlap the publishers' test "
                                  "fold, so these figures may not be printed as an R6 "
                                  "calibration row or compared to design 11.1.",
            "runs": results,
        })
        log.info("wrote %s (supplement, not a calibration)", out)
        return 0

    out = repo_path("results") / "r6_calibration.json"
    write_json(out, {
        "design_ref": "design.md 10 risk R6 / 10.2 (revision 8) / 11.3 item 3",
        "comparison_note": "ONLY these figures are legitimately comparable to the "
                           "literature values tabulated in design.md 11.1, because "
                           "they use the publishers' own split files. Literature "
                           "values must be read from the original tables by "
                           "citation-verifier before they are printed beside these.",
        "budget_note": "design 10.2 item 4: `runs` are trained on the full "
                       f"{r6cfg.get('max_epochs')}-epoch budget with early stopping "
                       "DISABLED and the best-validation checkpoint kept. "
                       "`superseded_runs_patience_stopped` are the earlier runs of the "
                       "same four cells under patience 15 after the design 6.5 floor: "
                       "they stay on disk and are PRINTED BESIDE the new figures "
                       "(design 10.2 item 5), never replaced silently. The analyst's "
                       "'cannot discriminate' verdict stands on those older rows.",
        "runs": results,
        "superseded_runs_patience_stopped": _previous_runs(
            a.run_root, {r["run_id"] for r in results}),
    })
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
