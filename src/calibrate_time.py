"""
calibrate_time.py -- the measurement gate of design.md § 9.0.3 / § 12 step 5b.

Design revision 4 refuses to re-derive a GPU-hour total from unmeasured per-epoch
rates. Only two cells had ever been measured (KIBA M2 = 8.26 s/epoch, KIBA M3 ~ 1.3).
This script measures the rest cheaply and writes `results/time_calibration.json`:

  * every (dataset x NEURAL setting): **3 epochs**, timed per epoch, on fold 0 of the
    random regime (the largest training set, i.e. the pessimistic case). The first
    epoch carries CUDA warm-up and cuDNN autotuning, so the steady-state rate is taken
    from epochs 2..n and both are reported.
  * every (dataset x TREE setting): one full fit on the fold-0 training set, timed.
  * every (dataset x ANALYTIC setting): the full computation, timed.
  * from those rates: the projected minutes per final run at the protocol's own epoch
    budget (`training.max_epochs`), and the projected hours of the design 9.2 blocks.

Nothing here writes a run directory: these are timings, not results. No number in the
output is estimated -- `seconds_per_epoch` is measured or the cell is reported as
`not_measured`.

CLI:
    python calibrate_time.py                      # everything
    python calibrate_time.py --datasets davis --settings M1_deepdta
    python calibrate_time.py --epochs 3 --out ../results/time_calibration.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, write_json

import data as datamod
import train as trainmod
from models import ANALYTIC_SETTINGS, NEURAL_SETTINGS, TREE_SETTINGS

ALL = list(NEURAL_SETTINGS) + list(TREE_SETTINGS) + list(ANALYTIC_SETTINGS)


def measure_cell(dataset: str, setting: str, regime: str, fold: int, epochs: int,
                 log, processed_dir=None, splits_dir=None) -> dict:
    bundle = datamod.load_bundle(dataset, processed_dir)
    f = datamod.load_fold(dataset, regime, fold, splits_dir)
    enc = datamod.prepare_fold_features(
        bundle, f, need_graphs=(setting == "M2_graphdta"), log=log)
    params = trainmod.default_params(setting)
    seed = utils.seed_for(fold, setting)
    utils.set_seed(seed)
    out = {"dataset": dataset, "setting": setting, "regime": regime, "fold": fold,
           "n_train_pairs": int(f.train.size), "n_val_pairs": int(f.val.size),
           "params": params, "measured": True}

    if setting in NEURAL_SETTINGS:
        rows: list[dict] = []
        t0 = time.perf_counter()
        res = trainmod.train_neural(setting, enc, f, params, seed, False, log, rows,
                                    max_epochs=epochs, patience=10**6, min_epochs=0)
        wall = time.perf_counter() - t0
        per = [float(r["seconds"]) for r in rows]
        out.update({
            "kind": "neural",
            "epochs_timed": len(per),
            "seconds_per_epoch_all": round(float(np.mean(per)), 3),
            "seconds_first_epoch": round(per[0], 3),
            "seconds_per_epoch_steady": (round(float(np.mean(per[1:])), 3)
                                         if len(per) > 1 else None),
            "wall_seconds_including_setup": round(wall, 2),
            "n_parameters": res["cost"]["n_parameters"],
            "max_allocated_gb": res["cost"].get("max_allocated_gb"),
            "peak_working_set_gb": res["cost"].get("peak_working_set_gb"),
        })
    elif setting in TREE_SETTINGS:
        view = "ecfp" if setting == "C1a_rf_ecfp" else "ecfp_aac"
        X = datamod.pair_feature_matrix(enc, f.train, view).astype(np.float32)
        y = bundle.y[f.train].astype(np.float64)
        from models.baselines import fit_forest

        t0 = time.perf_counter()
        model, info = fit_forest(X, y, params, seed)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        Xte = datamod.pair_feature_matrix(enc, f.test, view).astype(np.float32)
        model.predict(Xte)
        out.update({"kind": "tree", "fit_seconds": round(fit_s, 2),
                    "predict_seconds": round(time.perf_counter() - t1, 2),
                    "n_features": int(X.shape[1]),
                    "fallback_used": info["fallback_used"],
                    "peak_working_set_gb": utils.host_ram_report().get(
                        "peak_working_set_gb")})
    else:
        t0 = time.perf_counter()
        res = trainmod.run_analytic(setting, enc, f, log)
        out.update({"kind": "analytic",
                    "seconds": round(time.perf_counter() - t0, 3),
                    "val_mse": res["cost"].get("val_mse")})
    return out


def project(results: list[dict], max_epochs: int) -> dict:
    """Minutes per final run, from the MEASURED rates only."""
    proj = {}
    for r in results:
        key = f"{r['dataset']}/{r['setting']}"
        if r["kind"] == "neural":
            rate = r["seconds_per_epoch_steady"] or r["seconds_per_epoch_all"]
            proj[key] = {
                "basis": "seconds_per_epoch_steady x max_epochs",
                "seconds_per_epoch": rate,
                "minutes_full_budget": round(rate * max_epochs / 60.0, 2),
                "note": "upper bound: early stopping usually ends a run sooner, but "
                        "with the design 6.5 epoch floor it cannot end before 30",
                "minutes_at_epoch_floor_30": round(rate * 30 / 60.0, 2),
            }
        elif r["kind"] == "tree":
            proj[key] = {"basis": "measured fit + predict",
                         "minutes_full_budget": round(
                             (r["fit_seconds"] + r["predict_seconds"]) / 60.0, 2)}
        else:
            proj[key] = {"basis": "measured",
                         "minutes_full_budget": round(r["seconds"] / 60.0, 3)}
    return proj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Per-epoch time calibration (design 9.0.3).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--settings", nargs="+", default=ALL)
    ap.add_argument("--regime", default="random")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    log = utils.get_logger("calibrate_time")
    results, failures = [], []
    for ds in a.datasets:
        for setting in a.settings:
            log.info("measuring %s / %s ...", ds, setting)
            try:
                r = measure_cell(ds, setting, a.regime, a.fold, a.epochs, log,
                                 a.processed_dir, a.splits_dir)
                results.append(r)
                log.info("  %s", {k: v for k, v in r.items()
                                  if k in ("seconds_per_epoch_steady", "fit_seconds",
                                           "seconds", "wall_seconds_including_setup")})
            except Exception as exc:                       # never fabricate a rate
                log.error("  FAILED: %r", exc)
                failures.append({"dataset": ds, "setting": setting, "error": repr(exc),
                                 "measured": False})
    report = {
        "design_ref": "design.md 9.0.3 (calibration gate), 12 step 5b",
        "method": f"{a.epochs} timed epochs per neural cell on "
                  f"{a.regime} fold {a.fold} (the largest training set), published "
                  "default hyperparameters; one full fit per tree cell; the full "
                  "computation per analytic cell. No run directories are written.",
        "generated": utils.env_report()["timestamp"],
        "git_commit": utils.git_commit(),
        "max_epochs_budget": int(CFG["training"]["max_epochs"]),
        "min_epochs_before_early_stop": int(
            CFG["training"].get("min_epochs_before_early_stop", 0)),
        "cells": results,
        "not_measured": failures,
        "projection_minutes_per_run": project(results,
                                              int(CFG["training"]["max_epochs"])),
    }
    out = a.out or (repo_path("results") / "time_calibration.json")
    write_json(out, report)
    log.info("wrote %s (%d cells measured, %d failed)", out, len(results),
             len(failures))
    return 0


if __name__ == "__main__":
    sys.exit(main())
