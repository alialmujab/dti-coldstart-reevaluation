"""
train.py -- trains / fits ONE (dataset x regime x fold x setting) cell and writes one
run directory.

Implements design.md:
  * 5.1  the fixed order of operations: the manifest is loaded first (never created),
         then every data-dependent transform is fitted on the training subset only,
         then encoding, then training with early stopping on the validation subset,
         and the test subset is touched exactly once at the end
  * 6    fixed (not tuned) training settings: batch 256, Adam, max 150 epochs,
         early stopping patience 15 on validation MSE, bf16 AMP
  * 9.6  the run directory: config.json, env.json, metrics.json, predictions.parquet,
         train_log.csv, stdout.log, ci_validation.json, split_audit.json and (fold 1
         only) best.pt; run-id carries the git commit; the runner refuses to start on
         a dirty working tree
  * 8.2  for an A5 regime the `--arm` selects the training condition; every arm is
         evaluated on the SINGLE shared evaluation set E(k) of the manifest, which is
         what makes the novelty / diversity decomposition exactly additive (revision 2
         replaced revision 1's two-test-set construction)

CLI:
    python train.py --dataset davis --regime colddrug --fold 1 --setting M1_deepdta
    python train.py ... --quick            # 1 epoch on a small subsample (smoke test)
    python train.py ... --params-json '{"n_filters":64,...}'
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, write_json

import data as datamod
import metrics as M
from models import ANALYTIC_SETTINGS, NEURAL_SETTINGS, TREE_SETTINGS
from models.baselines import (
    constant_predictor,
    fit_forest,
    nn_copy_predict,
    rf_default_params,
)
from models.deepdta import DeepDTA
from models.graphdta import GraphDTA
from models.mlp import FeatureMLP

ALL_SETTINGS = NEURAL_SETTINGS + TREE_SETTINGS + ANALYTIC_SETTINGS
ARMS = ["cold", "warm", "full"]      # design 8.2.1; only trainable arms are passed here
QUICK_PAIRS = 1500
QUICK_EPOCHS = 1
# design 10.2 item 4: the ONE regime for which the fixed-epoch budget (early stopping
# disabled) is legal. Read from config.yaml so it is not a second hard-coded truth.
R6_REGIME = str((CFG.get("r6") or {}).get("regime", "published6"))


def assert_fixed_epoch_budget_allowed(regime: str, fixed_epoch_budget: bool) -> bool:
    """design 10.2 item 4 (revision 8, J1): the fixed epoch budget with early stopping
    DISABLED is granted to the R6 calibration block alone.

    Every other block is governed by design 6.5 -- patience 15 counted after a
    30-epoch floor -- and that clause was argued over five audit rounds. Disabling a
    stopping rule for a block that reports a p-value, or for one whose cells are
    compared on an equal budget, would be a protocol change made from a call site, so
    the check lives here, in the one place `run_one` always passes through.
    """
    if fixed_epoch_budget and regime != R6_REGIME:
        raise SystemExit(
            f"ABORT: fixed_epoch_budget=True was passed for regime {regime!r}. "
            f"design 10.2 item 4 grants it to the r6 block only (regime "
            f"{R6_REGIME!r}); design 6.5's epoch floor and patience 15 govern every "
            "other block and may not be disabled from a call site.")
    return True


def resolve_epoch_budget(tcfg: dict, max_epochs: int | None, patience: int | None,
                         min_epochs: int | None, quick: bool,
                         disable_early_stopping: bool) -> dict:
    """The epoch budget of one run: `max_ep`, `pat`, `min_ep` and the budget mode.

    design 10.2 item 4 makes `early_stopping_patience` INOPERATIVE for the r6 block
    (it is set beyond the last epoch, so the counter can never reach it) and the
    design 6.5 floor moot, while the best-validation checkpoint rule is untouched.

    What that rule now rests on is design 10.2 item 5's parameter-free argument: the
    fixed budget has NO free parameter (`max_epochs = 150` is the value design 6.4 fixed
    for every setting on 2026-12-08, and the checkpoint rule is unchanged), so there is
    no quantity a reader could suspect of having been chosen to suit a number. The
    earlier "weakly dominant in convergence / the patience-stopped trajectory is a
    prefix of the fixed-budget one" justification was WITHDRAWN as measured-false in
    design revision 8a (K1) and must not be restated here: with
    `training.cudnn_benchmark = True` (design 9.6, measured in design 10.3) two
    invocations of one cell are not one trajectory, and the two R6 invocations are
    measured to diverge at epoch 1. See design 10.2 item 5, 9.6 and 10.3.
    """
    max_ep = int(max_epochs if max_epochs is not None else tcfg["max_epochs"])
    pat = int(patience if patience is not None else tcfg["early_stopping_patience"])
    # design 6.5 (revision 4): the patience counter may not start before this epoch
    min_ep = int(min_epochs if min_epochs is not None
                 else tcfg.get("min_epochs_before_early_stop", 0))
    if quick:
        max_ep, pat, min_ep = QUICK_EPOCHS, 1, 0
    if disable_early_stopping:
        pat = max_ep + 1
        min_ep = max_ep
    return {"max_epochs": max_ep, "patience": pat, "min_epochs": min_ep,
            "early_stopping_disabled": bool(disable_early_stopping),
            "training_budget_mode": ("fixed_epoch_budget" if disable_early_stopping
                                     else "early_stopping")}


# ============================================================== neural plumbing
class DeviceTensors:
    """Entity-indexed tensors kept on the GPU; batches are gathered by index.

    This replaces a torch DataLoader on purpose: the entity tables are at most a few
    MB (442 x 1200 int tokens, 2111 x 2048 bits), so there is nothing to stream and
    Windows worker spawn would be pure overhead (researcher-profile DataLoader note).
    """

    def __init__(self, enc: datamod.EncodedData, device, need: tuple[str, ...]):
        import torch

        self.device = device
        self.enc = enc
        b = enc.bundle
        self.drug_of_pair = torch.as_tensor(b.drug_idx, device=device)
        self.target_of_pair = torch.as_tensor(b.target_idx, device=device)
        self.y = torch.as_tensor(b.y.astype(np.float32), device=device)
        self.drug_tokens = (
            torch.as_tensor(enc.drug_tokens, device=device)
            if "drug_tokens" in need else None
        )
        self.prot_tokens = (
            torch.as_tensor(enc.prot_tokens, device=device)
            if "prot_tokens" in need else None
        )
        self.ecfp = None
        self.aac = None
        if "features" in need:
            self.ecfp = torch.as_tensor(enc.ecfp.astype(np.float32), device=device)
            self.aac = torch.as_tensor(enc.aac_scaled.astype(np.float32), device=device)
        self.graphs = enc.graphs

    def batch(self, pair_idx_np: np.ndarray, setting: str) -> dict:
        import torch

        idx = torch.as_tensor(pair_idx_np, device=self.device)
        d = self.drug_of_pair[idx]
        t = self.target_of_pair[idx]
        out = {"y": self.y[idx]}
        if setting == "M1_deepdta":
            out["drug_tokens"] = self.drug_tokens[d]
            out["prot_tokens"] = self.prot_tokens[t]
        elif setting == "M2_graphdta":
            from torch_geometric.data import Batch

            dl = [self.graphs[i] for i in d.detach().cpu().numpy()]
            out["graph_batch"] = Batch.from_data_list(dl).to(self.device)
            out["prot_tokens"] = self.prot_tokens[t]
        elif setting == "M3_mlp":
            out["features"] = torch.cat([self.ecfp[d], self.aac[t]], dim=1)
        elif setting == "C2_ligand_only":
            out["features"] = self.ecfp[d]
        elif setting == "C3_target_only":
            out["features"] = self.aac[t]
        else:
            raise KeyError(setting)
        return out


def build_model(setting: str, enc: datamod.EncodedData, params: dict):
    embed = int(CFG["training"]["embed_dim"])
    n_smi = len(enc.vocabs["smiles"])
    n_prot = len(enc.vocabs["protein"])
    if setting == "M1_deepdta":
        return DeepDTA(n_smi, n_prot, n_filters=params["n_filters"],
                       filter_width=params["filter_width"], dropout=params["dropout"],
                       embed_dim=embed)
    if setting == "M2_graphdta":
        return GraphDTA(n_prot, node_dim=datamod.GRAPH_NODE_DIM,
                        gin_hidden=params["gin_hidden"],
                        n_gin_layers=params["n_gin_layers"],
                        dropout=params["dropout"], embed_dim=embed)
    if setting in ("M3_mlp", "C2_ligand_only", "C3_target_only"):
        dims = {"M3_mlp": enc.ecfp.shape[1] + enc.aac_scaled.shape[1],
                "C2_ligand_only": enc.ecfp.shape[1],
                "C3_target_only": enc.aac_scaled.shape[1]}[setting]
        return FeatureMLP(dims, hidden=params["hidden"], n_layers=params["n_layers"],
                          dropout=params["dropout"], setting=setting)
    raise KeyError(setting)


def default_params(setting: str) -> dict:
    if setting == "M1_deepdta":
        return DeepDTA.default_params()
    if setting == "M2_graphdta":
        return GraphDTA.default_params()
    if setting in ("M3_mlp", "C2_ligand_only", "C3_target_only"):
        return FeatureMLP.default_params(setting)
    if setting in TREE_SETTINGS:
        return rf_default_params()
    return {}


def _predict(model, dt: DeviceTensors, pair_idx: np.ndarray, setting: str,
             batch_size: int, amp_dtype) -> np.ndarray:
    import torch

    model.eval()
    out = np.empty(pair_idx.size, dtype=np.float64)
    pos = 0
    with torch.no_grad():
        for bidx in datamod.iterate_batches(pair_idx, batch_size, shuffle=False):
            batch = dt.batch(bidx, setting)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=dt.device.type == "cuda"):
                pred = model(batch)
            out[pos:pos + bidx.size] = pred.float().detach().cpu().numpy()
            pos += bidx.size
    return out


def train_neural(
    setting: str, enc: datamod.EncodedData, fold: datamod.Fold, params: dict,
    seed: int, quick: bool, log, logfile_rows: list,
    max_epochs: int | None = None, patience: int | None = None,
    min_epochs: int | None = None, report_cb=None,
    disable_early_stopping: bool = False,
) -> dict:
    import torch

    tcfg = CFG["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = getattr(torch, tcfg["amp_dtype"])
    torch.backends.cudnn.benchmark = bool(tcfg["cudnn_benchmark"])

    model = build_model(setting, enc, params).to(device)
    need = tuple(getattr(model, "needs", ("features",)))
    dt = DeviceTensors(enc, device, need)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["lr"]))
    lossf = torch.nn.MSELoss()
    bs = int(tcfg["batch_size"])
    budget = resolve_epoch_budget(tcfg, max_epochs, patience, min_epochs, quick,
                                  disable_early_stopping)
    max_ep, pat, min_ep = (budget["max_epochs"], budget["patience"],
                           budget["min_epochs"])
    if budget["early_stopping_disabled"]:
        log.info("design 10.2 item 4: early stopping DISABLED -- the fixed budget of "
                 "%d epochs is consumed in full (patience %d is inoperative, the "
                 "design 6.5 floor is moot)", max_ep, pat)

    rng = np.random.default_rng(seed)
    best = {"val_mse": float("inf"), "epoch": -1, "state": None}
    t0 = time.perf_counter()
    bad = 0
    for ep in range(1, max_ep + 1):
        model.train()
        tot, n = 0.0, 0
        ep0 = time.perf_counter()
        for bidx in datamod.iterate_batches(fold.train, bs, shuffle=True, rng=rng):
            batch = dt.batch(bidx, setting)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                pred = model(batch)
                loss = lossf(pred.float(), batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           float(tcfg["grad_clip_norm"]))
            opt.step()
            tot += float(loss.detach()) * bidx.size
            n += bidx.size
        train_mse = tot / max(n, 1)
        val_pred = _predict(model, dt, fold.val, setting, bs, amp_dtype)
        val_mse = float(np.mean((val_pred - enc.bundle.y[fold.val].astype(np.float64)) ** 2))
        logfile_rows.append({
            "epoch": ep, "train_mse": round(train_mse, 6), "val_mse": round(val_mse, 6),
            "lr": float(params["lr"]), "seconds": round(time.perf_counter() - ep0, 3),
        })
        improved = val_mse < best["val_mse"] - 1e-9
        if improved:
            best = {"val_mse": val_mse, "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1 or improved:
            log.info("epoch %3d train_mse %.4f val_mse %.4f%s", ep, train_mse, val_mse,
                     "  *" if improved else "")
        if report_cb is not None:
            # ASHA pruning (design 6.4): the callback may raise to stop this trial
            report_cb(ep, val_mse)
        if bad >= pat and ep >= min_ep:
            log.info("early stopping at epoch %d (best epoch %d, epoch floor %d)",
                     ep, best["epoch"], min_ep)
            break

    # re-audit RM-9: the WARM arm is early-stopped on a COLD validation set while
    # evaluated warm; design 8.2.3 declares the direction of that bias but its
    # MAGNITUDE was never measured. Scoring the LAST-epoch weights alongside the
    # selected ones bounds it for every neural run at the cost of one extra forward
    # pass, so the Results text can quote a number instead of a claimed sign.
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    last_val_mse = float(logfile_rows[-1]["val_mse"]) if logfile_rows else float("nan")
    test_mse_last = float("nan")
    if best["state"] is not None:
        pred_last = _predict(model, dt, fold.test, setting, bs, amp_dtype)
        y_te = enc.bundle.y[fold.test].astype(np.float64)
        test_mse_last = float(np.mean((pred_last - y_te) ** 2))
        model.load_state_dict(best["state"])
    train_seconds = time.perf_counter() - t0
    del last_state

    preds = {"test": _predict(model, dt, fold.test, setting, bs, amp_dtype)}
    infer_t0 = time.perf_counter()
    _ = _predict(model, dt, fold.test[: min(2048, fold.test.size)], setting, bs, amp_dtype)
    infer_seconds = time.perf_counter() - infer_t0

    return {
        "model": model,
        "preds": preds,
        "cost": {
            "n_parameters": utils.count_parameters(model),
            "train_seconds": round(train_seconds, 2),
            "epochs_run": len(logfile_rows),
            "best_epoch": best["epoch"],
            "best_val_mse": best["val_mse"],
            "val_mse": best["val_mse"],
            "max_epochs": max_ep,
            "patience": pat,
            "min_epochs_before_early_stop": min_ep,   # design 6.5
            # design 10.2 item 4: which budget rule produced this run. It is part of the
            # cell identity in aggregate.py, so a fixed-budget R6 run never evicts the
            # patience-stopped one it is printed beside.
            "early_stopping_disabled": budget["early_stopping_disabled"],
            "training_budget_mode": budget["training_budget_mode"],
            # design 8.4.1: a cell that stopped with its TRAINING loss still falling,
            # or whose training loss never beat the constant predictor on the data it
            # was fitting, is an unconverged optimisation -- not a cold-start finding
            "train_mse_first": (float(logfile_rows[0]["train_mse"])
                                if logfile_rows else None),
            "train_mse_last": (float(logfile_rows[-1]["train_mse"])
                               if logfile_rows else None),
            "train_mse_still_falling": (
                bool(float(logfile_rows[-1]["train_mse"])
                     < float(logfile_rows[max(0, len(logfile_rows) - 6)]["train_mse"]))
                if len(logfile_rows) >= 3 else None),
            "selection_sensitivity": {
                "val_mse_last_epoch": last_val_mse,
                "test_mse_last_epoch": test_mse_last,
                "note": "the checkpoint is selected on the validation set; for the A5 "
                        "WARM arm that set is COLD while the evaluation is warm "
                        "(design 8.2.3). The last-epoch score bounds the magnitude of "
                        "that mismatch instead of only asserting its direction "
                        "(re-audit RM-9).",
            },
            "inference_seconds_per_2048_pairs": round(infer_seconds, 3),
            "device": str(device),
            **utils.gpu_mem_report(),
            **utils.host_ram_report(),
        },
    }


# ================================================================ tree / analytic
def fit_tree(setting: str, enc, fold, params: dict, seed: int, log) -> dict:
    view = "ecfp" if setting == "C1a_rf_ecfp" else "ecfp_aac"
    Xtr = datamod.pair_feature_matrix(enc, fold.train, view).astype(np.float32)
    ytr = enc.bundle.y[fold.train].astype(np.float64)
    t0 = time.perf_counter()
    model, info = fit_forest(Xtr, ytr, params, seed)
    train_seconds = time.perf_counter() - t0
    log.info("%s fitted in %.1f s on X%s (fallback=%s)", setting, train_seconds,
             Xtr.shape, info["fallback_used"])
    preds = {}
    X = datamod.pair_feature_matrix(enc, fold.test, view).astype(np.float32)
    preds = {"test": model.predict(X).astype(np.float64)}
    # re-audit RM-8: the validation score exists for every setting, so "did this model
    # beat mean(y_train) on its own selection set?" is answerable for the forests too
    Xva = datamod.pair_feature_matrix(enc, fold.val, view).astype(np.float32)
    val_mse = float(np.mean((model.predict(Xva).astype(np.float64)
                             - enc.bundle.y[fold.val].astype(np.float64)) ** 2))
    n_nodes = None
    try:
        n_nodes = int(sum(t.tree_.node_count for t in model.estimators_))
    except Exception:
        pass
    return {
        "model": None,
        "preds": preds,
        "cost": {
            "train_seconds": round(train_seconds, 2),
            "val_mse": val_mse,
            "n_train_rows": int(Xtr.shape[0]),
            "n_features": int(Xtr.shape[1]),
            "n_tree_nodes": n_nodes,
            "device": "cpu",
            "learner_info": info,
            **utils.host_ram_report(),
        },
    }


def run_analytic(setting: str, enc, fold, log) -> dict:
    y = enc.bundle.y.astype(np.float64)
    preds, info = {}, {}
    t0 = time.perf_counter()
    val_pred = None
    if setting == "Z1_constant":
        preds["test"], info = constant_predictor(y[fold.train], fold.test.size)
        val_pred, _ = constant_predictor(y[fold.train], fold.val.size)
    elif setting == "Z2_nn_copy":
        side = "target" if fold.regime in ("coldtarget", "a5-C2") else "drug"
        b = enc.bundle
        if side == "drug":
            sim = datamod.drug_group_tanimoto(b)
            pos = datamod.group_positions(b, "drug")
        else:
            sim = datamod.target_group_identity(
                b, CFG["evaluation"].get("identity_convention", "alnlen"))
            pos = datamod.group_positions(b, "target")
        preds["test"], info = nn_copy_predict(enc, fold, side, sim, pos)
        val_pred, _ = nn_copy_predict(enc, fold, side, sim, pos, test_idx=fold.val)
    else:
        raise KeyError(setting)
    log.info("%s computed in %.2f s", setting, time.perf_counter() - t0)
    val_mse = (float(np.mean((val_pred - y[fold.val]) ** 2))
               if val_pred is not None else float("nan"))
    return {"model": None, "preds": preds,
            "cost": {"train_seconds": round(time.perf_counter() - t0, 3),
                     "val_mse": val_mse,          # re-audit RM-8
                     "device": "cpu", "baseline_info": info}}


# ========================================================================= runner
def _subsample_fold(fold: datamod.Fold, n: int, seed: int) -> datamod.Fold:
    rng = np.random.default_rng(seed)

    def take(a):
        if a is None:
            return None
        k = min(n, a.size)
        return np.sort(rng.choice(a, size=k, replace=False))

    fold.train = take(fold.train)
    fold.val = take(fold.val)
    fold.test = take(fold.test)
    return fold


def run_one(
    dataset: str,
    regime: str,
    fold_id: int,
    setting: str,
    params: dict | None = None,
    quick: bool = False,
    allow_dirty: bool = False,
    run_root: Path | None = None,
    splits_dir: Path | None = None,
    processed_dir: Path | None = None,
    tag: str | None = None,
    save_checkpoint: bool | None = None,
    arm: str | None = None,
    params_source: str = "default",
    parallel_workers: int = 1,
    hpo_meta: dict | None = None,
    fixed_epoch_budget: bool = False,
) -> dict:
    if setting not in ALL_SETTINGS:
        raise KeyError(f"unknown setting {setting!r}; known: {ALL_SETTINGS}")
    # design 10.2 item 4: the r6 block is the only one allowed the fixed epoch budget
    assert_fixed_epoch_budget_allowed(regime, fixed_epoch_budget)
    git = utils.require_clean_repo(allow_dirty)          # design 9.6 git gate
    datamod.verify_manifest_checksums(splits_dir)        # design 4.4 checksum gate
    processed_rep = datamod.verify_processed_checksums(processed_dir)  # MAJOR-9
    # design 9.6 seed formula with the manifests' zero-based fold ids; design 8.2.3
    # makes the A5 seed a function of (fold, setting, arm)
    seed = utils.seed_for(fold_id, setting) + (0 if arm is None
                                               else 500_000 * (1 + ARMS.index(arm)))
    utils.set_seed(seed)

    run_id = utils.make_run_id(dataset, regime, fold_id, setting, git["commit7"], arm)
    if tag:
        run_id = f"{run_id}_{tag}"
    if quick:
        run_id = f"{run_id}_QUICK"
    run_dir = utils.create_run_dir(run_id, run_root)
    log = utils.get_logger(f"run.{run_id}", run_dir / "stdout.log")
    log.info("run-id %s", run_id)
    log.info("seed %d (= 1000 * fold + setting_index)", seed)

    # --- step 1-3 of design 5.1: data and the pre-built manifest
    bundle = datamod.load_bundle(dataset, processed_dir)
    fold = datamod.load_fold(dataset, regime, fold_id, splits_dir, arm=arm)
    split_audit = datamod.assert_fold_is_leak_free(bundle, fold)
    if quick:
        fold = _subsample_fold(fold, QUICK_PAIRS, seed)
        log.info("QUICK mode: subsampled to n_train=%d n_val=%d n_test=%d",
                 fold.train.size, fold.val.size, fold.test.size)
    log.info("fold %s", fold.summary())

    # --- step 4-5: fit every data-dependent transform on TRAIN ONLY, then encode
    enc = datamod.prepare_fold_features(
        bundle, fold, need_graphs=(setting == "M2_graphdta"), log=log
    )
    if params is None:
        # design 6 / audit C3: an untuned run must be an explicit decision, never a
        # silent fallback. `params_source` records which it was and aggregate.py
        # refuses to build a table from a mixture.
        params = default_params(setting)
        params_source = "default" if params_source in (None, "hpo") else params_source
    log.info("params %s (source=%s)", params, params_source)

    # --- step 6: train
    timings: dict = {}
    train_rows: list[dict] = []
    with utils.timer("fit_seconds", timings, log):
        if setting in NEURAL_SETTINGS:
            res = train_neural(setting, enc, fold, params, seed, quick, log, train_rows,
                               max_epochs=(int(CFG["r6"]["max_epochs"])
                                           if fixed_epoch_budget else None),
                               disable_early_stopping=fixed_epoch_budget)
        elif setting in TREE_SETTINGS:
            res = fit_tree(setting, enc, fold, params, seed, log)
        else:
            res = run_analytic(setting, enc, fold, log)

    # --- re-audit RM-8: the constant-predictor floor on the VALIDATION set, i.e. the
    # selection set, so "this model learned nothing" is detectable per cell instead of
    # being something an auditor has to find by reading train_log.csv. design 8.4's
    # "everything collapses" conclusion is permitted ONLY with the floors reported.
    y64 = bundle.y.astype(np.float64)
    cells64 = M.cell_keys(bundle.drug_groups, bundle.target_groups)
    val_ref = M.reference_levels(y64[fold.val], cells64[fold.val], y64[fold.train])
    val_mse = res["cost"].get("val_mse")
    const_val = float(val_ref["const_predictor_mse"])
    margin = float(CFG["evaluation"].get("quarantine_margin_frac", 0.0))
    res["cost"]["val_reference_levels"] = val_ref
    res["cost"]["quarantine_margin_frac"] = margin
    # design 8.4.1 G4: the raw ratio is published so any reader can apply another
    # threshold without re-running anything
    res["cost"]["floor_ratio_val"] = (
        None if val_mse is None or not np.isfinite(val_mse) or const_val <= 0
        else float(val_mse / const_val))
    res["cost"]["beats_constant_on_val"] = (
        None if val_mse is None or not np.isfinite(val_mse)
        else bool(val_mse < const_val * (1.0 - margin)))
    res["cost"]["best_epoch_is_first"] = (
        None if res["cost"].get("best_epoch") is None
        else bool(int(res["cost"]["best_epoch"]) == 1))
    if res["cost"]["beats_constant_on_val"] is False:
        log.warning("THIS MODEL DID NOT BEAT mean(y_train) ON ITS OWN VALIDATION SET: "
                    "val_mse %.4f >= const floor %.4f (re-audit RM-8)",
                    val_mse, val_ref["const_predictor_mse"])
    if res["cost"]["best_epoch_is_first"]:
        log.warning("best epoch is 1: the validation curve never improved after the "
                    "first epoch (re-audit RM-8)")

    # design 8.4.1 (revision 4): the training-failure quarantine, as a FLAG that
    # excludes the row rather than a warning. A cell is a training failure when it
    # does not strictly beat mean(y_train) on its own VALIDATION set, or when its best
    # epoch is the first one while the TRAINING loss was still falling (the measured
    # KIBA GraphDTA pathology: val minimum at epoch 1, training MSE 4.53 -> 0.943 and
    # still descending, i.e. an unconverged optimisation the stopping rule produced).
    # design 8.4.1 (revision 6) splits the criterion in two:
    #   criterion 1 = the validation floor (best_val_mse vs mean(y_train), with margin)
    #   criterion 2 = best_epoch == 1 AND the training loss was still falling
    # `arm == "warm"` is EXEMPT FROM CRITERION 1 ONLY: design 8.2.3 deliberately
    # breaks the match between the WARM arm's selection set (cold V(k)) and its
    # evaluation set (warm E(k)), so a cold-validation floor test is structurally
    # invalid for that arm alone -- whether WARM is a model is decided by design 8.4.2
    # condition 1 on E(k). Criterion 2 applies to every arm, since it depends on no
    # distributional match.
    tf_reasons = []
    warm_exempt = (arm == "warm")
    # Found by the end-to-end slice, 2026-12-11: the design 8.3 ANALYTIC REFERENCES are
    # not trained models, so "training failure" is undefined for them. `Z1_constant` IS
    # the constant predictor, so it can never beat the constant predictor on the
    # validation set (its val MSE equals the floor exactly), and `Z2_nn_copy` fits
    # nothing either. Quarantining them would delete from the main table the very
    # reference rows design 8.3 and 11.0 require to be printed next to every MSE.
    # Criterion 2 is also undefined for them (no epochs), so both criteria are skipped
    # and the diagnostic ratio is still recorded.
    analytic_exempt = setting in ANALYTIC_SETTINGS
    if analytic_exempt:
        res["cost"]["analytic_reference_exempt_from_8_4_1"] = True
    if (res["cost"]["beats_constant_on_val"] is False
            and not warm_exempt and not analytic_exempt):
        tf_reasons.append("does_not_beat_constant_predictor_on_val")
    if res["cost"]["beats_constant_on_val"] is False and warm_exempt:
        res["cost"]["criterion1_exempt_warm_arm"] = True
        log.info("design 8.4.1: the WARM arm is exempt from criterion 1 (cold "
                 "validation set, warm evaluation -- design 8.2.3); floor_ratio_val "
                 "%.4f is reported as a diagnostic and 8.4.2 condition 1 decides on "
                 "E(k)", res["cost"]["floor_ratio_val"] or float("nan"))
    if (res["cost"].get("best_epoch_is_first")
            and res["cost"].get("train_mse_still_falling")
            and not analytic_exempt):
        tf_reasons.append("best_epoch_is_first_while_training_loss_still_falling")
    res["cost"]["training_failure"] = bool(tf_reasons)
    res["cost"]["training_failure_reasons"] = tf_reasons
    res["cost"]["flagged_by_criterion2"] = bool(
        "best_epoch_is_first_while_training_loss_still_falling" in tf_reasons)
    res["cost"]["training_failure_design_ref"] = "design.md 8.4.1 (revision 6)"
    if tf_reasons:
        log.error("TRAINING FAILURE (design 8.4.1): %s -- this run is quarantined out "
                  "of the main table and out of every A5 decomposition", tf_reasons)

    # --- step 7: the test subset is touched exactly once, here
    y_all = bundle.y.astype(np.float64)
    cells_all = M.cell_keys(bundle.drug_groups, bundle.target_groups)
    metrics_out: dict = {}
    ci_val: dict = {}
    pred_rows = []
    for split_name, pred in res["preds"].items():
        assert split_name == "test", split_name   # one evaluated split per run
        idx = fold.test
        yv = y_all[idx]
        metrics_out[split_name] = M.all_metrics(
            yv, pred,
            drug_ids=bundle.drug_ids[idx],
            target_ids=bundle.target_ids[idx],
            is_censored=bundle.is_censored[idx] if bundle.cfg["has_censored"] else None,
        )
        # design 11.0: the two reference levels are MANDATORY next to every MSE and
        # are computed on THIS evaluation set, plus design 2.5's noise floor/ceiling
        metrics_out[split_name]["reference_levels"] = M.reference_levels(
            yv, cells_all[idx], y_all[fold.train])
        ci_val[split_name] = M.validate_ci_implementation(
            yv, pred,
            n_sub=int(CFG["evaluation"]["ci_validation_subsample"]),
            seed=int(CFG["evaluation"]["ci_validation_seed"]),
        )
        # audit A3-C1: `drug_group` / `target_group` MUST travel with the predictions.
        # They are the resampling unit of design 7.1 step 2 (and the unit the splits
        # were grouped on); without them the cluster bootstrap falls back to raw
        # release IDs, which splits e.g. the 15 byte-identical ABL1 sequences into 15
        # independent clusters and makes every interval in the davis|coldtarget and
        # kiba|colddrug cells anti-conservative.
        for p_, d_, t_, dg_, tg_, yy, pp, cc in zip(
                idx, bundle.drug_ids[idx], bundle.target_ids[idx],
                bundle.drug_groups[idx], bundle.target_groups[idx], yv, pred,
                bundle.is_censored[idx]):
            pred_rows.append({"split": split_name, "pair_id": int(p_),
                              "drug_id": str(d_), "target_id": str(t_),
                              "drug_group": str(dg_), "target_group": str(tg_),
                              "y": float(yy), "y_pred": float(pp),
                              "is_censored": bool(cc)})
        log.info("[%s] const-floor %.4f  noise-floor %.5f",
                 split_name,
                 metrics_out[split_name]["reference_levels"]["const_predictor_mse"],
                 metrics_out[split_name]["reference_levels"]["noise_floor"]["mse_floor"])
        log.info("[%s] MSE %.4f  CI %.4f  Pearson %.4f  Spearman %.4f  tau-b %.4f",
                 split_name, metrics_out[split_name]["global"]["mse"],
                 metrics_out[split_name]["global"]["ci"],
                 metrics_out[split_name]["global"]["pearson"],
                 metrics_out[split_name]["global"]["spearman"],
                 metrics_out[split_name]["global"]["kendall_tau_b"])

    # --- design 9.6: the nine run artefacts
    import polars as pl

    pl.DataFrame(pred_rows).write_parquet(run_dir / "predictions.parquet",
                                          compression="zstd")
    write_json(run_dir / "config.json", {
        "run_id": run_id,
        "dataset": dataset,
        "regime": regime,
        "fold": fold_id,
        "setting": setting,
        "arm": arm,
        "a5_arm": arm,                       # design 9.6 key name
        "a5_manifest_sha256": (fold.manifest_sha256 if regime.startswith("a5-")
                               else None),
        "matched_train_pair_count": fold.info.get("matched_train_pair_count"),
        "setting_index": utils.seed_for(0, setting),
        "seed": seed,
        "params": params,
        "params_source": params_source,
        # re-audit RC-2: the DEGREE of any equal-budget violation, not just its name
        "hpo_cell": hpo_meta or {},
        # MAJOR-8: fold 0 is the tuning fold AND a reported fold; that is now a field
        # rather than only a sentence in the README
        "is_tuning_fold": bool(fold_id == datamod.fold_ids(dataset, regime,
                                                           splits_dir)[0]),
        "parallel": {"workers": int(parallel_workers),
                     "ran_in_parallel": int(parallel_workers) > 1,
                     "note": "with cudnn.benchmark=True results are not bit-wise "
                             "reproducible; the degree of concurrency is recorded so a "
                             "replicator knows the conditions (design 9.6)"},
        "processed_data": processed_rep["digests"],
        "fixed_training": dict(CFG["training"]),
        # design 10.2 item 4: the r6 block's budget override, recorded in the run's own
        # config so a figure can never be read without knowing which rule produced it
        "r6_fixed_epoch_budget": bool(fixed_epoch_budget),
        "training_budget_mode": ("fixed_epoch_budget" if fixed_epoch_budget
                                 else "early_stopping"),
        "quick_mode": bool(quick),
        "git": git,
        "manifest": {"path": fold.manifest_path, "sha256": fold.manifest_sha256},
        "fold_summary": fold.summary(),
        "data_provenance": enc.provenance,
        "design_ref": "design.md 5.1, 6, 9.6",
    })
    write_json(run_dir / "env.json", utils.env_report())
    write_json(run_dir / "metrics.json", {
        "run_id": run_id, "dataset": dataset, "regime": regime, "fold": fold_id,
        "setting": setting, "arm": arm, "params_source": params_source,
        # design 10.2 item 4: part of the cell identity in aggregate.py
        "training_budget_mode": ("fixed_epoch_budget" if fixed_epoch_budget
                                 else "early_stopping"),
        "params": params, "parallel_workers": int(parallel_workers),
        "hpo_cell": hpo_meta or {},
        "is_tuning_fold": bool(fold_id == datamod.fold_ids(dataset, regime,
                                                           splits_dir)[0]),
        "cost": res["cost"], "timings": timings,
        "splits": {k: int(v.size) for k, v in
                   (("train", fold.train), ("val", fold.val), ("test", fold.test))},
        # the measured truncation cost travels with every run: these numbers are
        # quoted in the paper's limitations section (design 3(c))
        "truncation": enc.provenance["truncation"],
        "label_dtype": str(bundle.y.dtype),
        "manifest": {"path": fold.manifest_path, "sha256": fold.manifest_sha256},
        "fold_info": fold.info,
        "metrics": metrics_out,
    })
    write_json(run_dir / "ci_validation.json", {
        "design_ref": "design.md 1.3 -- O(n log n) vs brute-force O(n^2)",
        "splits": ci_val,
    })
    write_json(run_dir / "split_audit.json", split_audit)
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "train_mse", "val_mse", "lr", "seconds"])
        w.writeheader()
        for r in train_rows:
            w.writerow(r)
    # design 9.6: a checkpoint only for the FIRST fold of each cell (folds are
    # zero-based in the manifests produced by data_splits.py)
    keep_ckpt = save_checkpoint if save_checkpoint is not None else (fold_id == 0)
    if keep_ckpt and res.get("model") is not None and not quick:
        import torch

        torch.save(res["model"].state_dict(), run_dir / "best.pt")

    log.info("run complete -> %s", run_dir)
    # `cost` is returned as well so a caller can report `epochs_run` / `best_epoch`
    # beside its figures without re-reading metrics.json (design 10.2 item 4)
    return {"run_id": run_id, "run_dir": str(run_dir), "metrics": metrics_out,
            "cost": res["cost"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train one cell (design 5.1/6/9.6).")
    ap.add_argument("--dataset", required=True, choices=["davis", "kiba"])
    ap.add_argument("--regime", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--setting", required=True, choices=list(ALL_SETTINGS))
    ap.add_argument("--params-json", default=None,
                    help="resolved hyperparameters; default = published centre")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 epoch, subsample")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="DEBUG ONLY -- stamps dirty=true into config.json")
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--arm", default=None, choices=ARMS,
                    help="required for the A5 regimes a5-C1 / a5-C2 (design 8.2.1)")
    ap.add_argument("--params-source", default=None,
                    choices=["hpo", "hpo_short", "hpo_quick", "hpo_failed_trials",
                             "default", "explicit", "measurement"],
                    help="recorded in config.json; aggregate.py refuses a mixture")
    ap.add_argument("--parallel-workers", type=int, default=1,
                    help="how many runs were executing concurrently (recorded)")
    ap.add_argument("--hpo-meta-json", default=None,
                    help="the HPO cell's trial counts / budget_equal, recorded as-is")
    a = ap.parse_args(argv)
    src = a.params_source or ("explicit" if a.params_json else "default")
    out = run_one(
        a.dataset, a.regime, a.fold, a.setting,
        params=json.loads(a.params_json) if a.params_json else None,
        quick=a.quick, allow_dirty=a.allow_dirty, run_root=a.run_root,
        splits_dir=a.splits_dir, processed_dir=a.processed_dir, tag=a.tag, arm=a.arm,
        params_source=src, parallel_workers=a.parallel_workers,
        hpo_meta=json.loads(a.hpo_meta_json) if a.hpo_meta_json else None,
    )
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("metrics", "cost")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
