"""
budget_estimate.py -- recompute the design § 9.2 totals FROM MEASURED RATES ONLY.

design.md revision 4 § 9.0 refuses to re-derive a GPU-hour total from unmeasured
per-epoch rates, and the coordinator refuses to approve a budget before the
measurement exists. This script reads

    results/time_calibration.json      (per-epoch rates, design 9.0.3 / step 5b)
    results/hpo_asha_calibration.json  (the measured ASHA saving, optional)
    data/splits/*.json                 (the real fold counts)
    configs/a5.json                    (the real A5 settings and fold count)

and prints / writes `results/budget_estimate.json`. Every line is either measured or
explicitly marked `not_measured`; nothing is interpolated. Cells whose rate was not
measured are listed and excluded from the total, so the total is always a **lower
bound with a named gap** rather than a guess.

CLI:
    python budget_estimate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import utils
from utils import CFG, repo_path, write_json

import data as datamod

CHEAP = ["M3_mlp", "C1a_rf_ecfp", "C1b_rf_ecfp_aac", "C2_ligand_only",
         "C3_target_only", "Z1_constant", "Z2_nn_copy"]
DEEP = ["M1_deepdta", "M2_graphdta"]
GPU_SETTINGS = set(DEEP) | {"M3_mlp", "C2_ligand_only", "C3_target_only"}


def _minutes(proj: dict, ds: str, setting: str) -> float | None:
    key = f"{ds}/{setting}"
    if key in proj:
        return float(proj[key]["minutes_full_budget"])
    # C1b differs from C1a only by the 20 AAC columns; if only one was measured, say so
    if setting == "C1b_rf_ecfp_aac" and f"{ds}/C1a_rf_ecfp" in proj:
        return float(proj[f"{ds}/C1a_rf_ecfp"]["minutes_full_budget"])
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Budget from measured rates (design 9.0).")
    ap.add_argument("--calibration", type=Path, default=None)
    ap.add_argument("--asha", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=None,
                    help="override B for a what-if total (design 13 item 14 offers "
                         "B = 8 as the second option); does NOT change config.yaml")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    log = utils.get_logger("budget")

    calp = a.calibration or (repo_path("results") / "time_calibration.json")
    if not calp.is_file():
        raise SystemExit(f"ABORT: {calp} missing -- run calibrate_time.py first "
                         "(design 9.0.3 gate).")
    cal = json.loads(calp.read_text(encoding="utf-8"))
    proj = cal["projection_minutes_per_run"]

    datasets = ["davis", "kiba"]
    regimes = CFG["runtime"]["regimes"]
    blocks, missing = {}, []

    # ---- main grid: measured minutes x the real fold counts
    for name, settings in (("cheap", CHEAP), ("deep", DEEP)):
        gpu_min = cpu_min = 0.0
        n_runs = 0
        for ds in datasets:
            for regime in regimes:
                n_folds = len(datamod.fold_ids(ds, regime))
                for s in settings:
                    m = _minutes(proj, ds, s)
                    n_runs += n_folds
                    if m is None:
                        missing.append({"block": name, "dataset": ds, "setting": s,
                                        "n_runs": n_folds})
                        continue
                    if s in GPU_SETTINGS:
                        gpu_min += m * n_folds
                    else:
                        cpu_min += m * n_folds
        blocks[name] = {"n_runs_planned": n_runs,
                        "gpu_hours_measured_part": round(gpu_min / 60.0, 2),
                        "cpu_hours_measured_part": round(cpu_min / 60.0, 2)}

    # ---- A5: WARM everywhere + matched COLD where the manifest says `train`
    a5cfg = json.loads((repo_path("a5_config")).read_text(encoding="utf-8"))
    a5_settings = [a5cfg["settings_map"][s] for s in a5cfg["settings"]]
    warm = cold = 0
    a5_gpu = a5_cpu = 0.0
    for ds in datasets:
        for control in a5cfg["controls"]:
            man = datamod.read_manifest(ds, f"a5-{control}")
            for f in man["folds"]:
                arms = 1 + (1 if f["arms"]["cold"]["source"] == "train" else 0)
                warm += 1
                cold += arms - 1
                for s in a5_settings:
                    m = _minutes(proj, ds, s)
                    if m is None:
                        missing.append({"block": "a5", "dataset": ds, "setting": s,
                                        "n_runs": arms})
                        continue
                    if s in GPU_SETTINGS:
                        a5_gpu += m * arms
                    else:
                        a5_cpu += m * arms
    blocks["a5"] = {"n_warm_runs": warm * len(a5_settings),
                    "n_matched_cold_runs": cold * len(a5_settings),
                    "gpu_hours_measured_part": round(a5_gpu / 60.0, 2),
                    "cpu_hours_measured_part": round(a5_cpu / 60.0, 2)}

    # ---- R6: M1 + M2 once per dataset
    r6 = 0.0
    for ds in datasets:
        for s in DEEP:
            m = _minutes(proj, ds, s)
            if m is None:
                missing.append({"block": "r6", "dataset": ds, "setting": s, "n_runs": 1})
            else:
                r6 += m
    blocks["r6"] = {"n_runs": 2 * len(datasets),
                    "gpu_hours_measured_part": round(r6 / 60.0, 2)}

    # ---- HPO: B trials per tunable cell, with the MEASURED ASHA saving if available
    # The ASHA pruning fraction is read PER REGIME where it was measured, because the
    # auditor refused to generalise one cold-regime cell: a real random-regime run used
    # 94 % of the epoch budget against 42-46 % for the cold ones, and 14 of the 42 HPO
    # cells are random. Any regime without its own measurement falls back to the most
    # pessimistic measured fraction, and the choice is recorded per regime.
    ashap = a.asha or (repo_path("results") / "hpo_asha_calibration.json")
    asha_files = sorted(Path(ashap).parent.glob("hpo_asha_calibration*.json"))
    measured_fracs, asha_cells = {}, {}
    for p in asha_files:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cell = str(obj.get("cell", ""))
        # cell == "{dataset}_{regime}_{setting}"
        reg = next((r for r in regimes if f"_{r}_" in cell), None)
        if reg is None:
            continue
        fr = obj.get("measured_epoch_fraction_including_orphans") or obj.get(
            "measured_epoch_fraction_vs_unpruned")
        if fr is None:
            continue
        # keep the most pessimistic measurement per regime
        if reg not in measured_fracs or float(fr) > measured_fracs[reg]:
            measured_fracs[reg] = float(fr)
            asha_cells[reg] = {"cell": cell, "file": p.name,
                               "fraction": float(fr),
                               "n_trials_failed": obj.get("n_trials_failed"),
                               "includes_orphan_epochs": bool(
                                   obj.get("measured_epoch_fraction_including_orphans"))}
    fallback = max(measured_fracs.values()) if measured_fracs else None
    frac_used = {r: measured_fracs.get(r, fallback) for r in regimes}
    b = int(a.trials or CFG["tuning"]["n_trials"])
    tunable = [s for s in CHEAP + DEEP if s not in ("Z1_constant", "Z2_nn_copy")]
    hpo_gpu = hpo_cpu = 0.0
    frac = fallback
    for ds in datasets:
        for regime in regimes:
            fr = frac_used.get(regime)
            for s in tunable:
                m = _minutes(proj, ds, s)
                if m is None:
                    missing.append({"block": "hpo", "dataset": ds, "setting": s,
                                    "n_runs": b})
                    continue
                cost = m * b * (float(fr) if fr else 1.0)
                if s in GPU_SETTINGS:
                    hpo_gpu += cost
                else:
                    hpo_cpu += cost
    blocks["hpo"] = {
        "n_cells": len(datasets) * len(regimes) * len(tunable),
        "trials_per_cell": b,
        # per-regime fractions, each from its own measured cell (orphan-inclusive =
        # the conservative reading), with the regime that had to borrow one named
        "asha_epoch_fraction_per_regime": frac_used,
        "asha_measured_cells_per_regime": asha_cells,
        "asha_regimes_without_their_own_measurement": [
            r for r in regimes if r not in measured_fracs],
        "asha_fallback_fraction_used_for_those": fallback,
        "asha_source": str(ashap) if asha else "NOT MEASURED -> no pruning discount "
                                               "applied (upper bound)",
        "gpu_hours_measured_part": round(hpo_gpu / 60.0, 2),
        "cpu_hours_measured_part": round(hpo_cpu / 60.0, 2),
    }

    # ---- how much the "full budget" upper bound overstates a real run.
    # Measured, not guessed: every finished run in runs/ records `epochs_run` and the
    # `max_epochs` it was allowed, so the ratio is observable. Runs made BEFORE the
    # design 6.5 epoch floor existed are excluded, because the floor changes the rule.
    import aggregate as agg

    ev = []
    allruns = agg.collect_runs(include_quick=False, include_measure=True,
                               include_verify=True)
    if not allruns.is_empty():
        for p in sorted(Path(repo_path("runs")).glob("*/metrics.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            c = m.get("cost") or {}
            if not c.get("epochs_run") or not c.get("max_epochs"):
                continue
            if not c.get("min_epochs_before_early_stop"):
                continue            # pre-floor run: its stopping rule is superseded
            ev.append({"run_id": m["run_id"], "dataset": m["dataset"],
                       "regime": m["regime"], "setting": m["setting"],
                       "epochs_run": int(c["epochs_run"]),
                       "max_epochs": int(c["max_epochs"]),
                       "best_epoch": c.get("best_epoch"),
                       "fraction_of_budget_used": round(
                           c["epochs_run"] / c["max_epochs"], 4)})
    early = {
        "n_runs_with_the_epoch_floor": len(ev),
        "runs": ev,
        "mean_fraction_of_budget_used": (round(
            sum(e["fraction_of_budget_used"] for e in ev) / len(ev), 4) if ev else None),
        "settings_covered": sorted({e["setting"] for e in ev}),
        "caveat": "measured only on the settings/datasets listed in settings_covered; "
                  "for every other cell the overstatement of the full-budget figure is "
                  "NOT MEASURED YET and must not be guessed",
    }

    total_gpu = sum(v.get("gpu_hours_measured_part", 0.0) for v in blocks.values())
    total_cpu = sum(v.get("cpu_hours_measured_part", 0.0) for v in blocks.values())
    report = {
        "design_ref": "design.md 9.0 / 9.2 recomputed from measurement",
        "inputs": {"time_calibration": str(calp),
                   "time_calibration_git": cal.get("git_commit"),
                   "asha_calibration": str(ashap) if asha else None},
        "max_epochs": int(CFG["training"]["max_epochs"]),
        "min_epochs_before_early_stop": int(
            CFG["training"].get("min_epochs_before_early_stop", 0)),
        "blocks": blocks,
        "total_gpu_hours_measured_part": round(total_gpu, 2),
        "total_cpu_hours_measured_part": round(total_cpu, 2),
        "cells_without_a_measured_rate": missing,
        # audit MINOR: an empty list above would overstate the coverage. These are the
        # honest limits of what was measured.
        "measurement_coverage_caveats": [
            "every per-epoch rate in results/time_calibration.json was measured on the "
            "RANDOM regime, fold 0 only -- the cold regimes have the same per-epoch "
            "cost but stop earlier, which is what `early_stopping_evidence` quantifies",
            "C1b_rf_ecfp_aac was NEVER measured: its figure reuses the measured "
            "C1a_rf_ecfp fit, which differs only by the 20 AAC columns appended to the "
            "2,048-bit fingerprint",
            "the A5 arms are costed with the main-grid rate of the same setting; their "
            "training sets are smaller (N* <= N_parent), so those figures are upper "
            "bounds",
        ],
        "early_stopping_evidence": early,
        "note_on_the_total": "the HPO figure already uses the orphan-inclusive "
                             "(conservative) fraction of each measured cell, so this "
                             "total IS the conservative one",
        "total_gpu_hours_scaled_by_measured_early_stopping": (
            round(total_gpu * early["mean_fraction_of_budget_used"], 2)
            if early["mean_fraction_of_budget_used"] else None),
        "caveats": [
            "neural minutes assume the FULL epoch budget; early stopping (never before "
            "epoch 30) usually ends a run sooner, so the neural figures are upper "
            "bounds",
            "every number here is derived from a measured rate; cells listed in "
            "`cells_without_a_measured_rate` are EXCLUDED, so the total is a lower "
            "bound with a named gap",
            "the HPO figure is an upper bound unless an ASHA calibration file exists",
        ],
    }
    out = a.out or (repo_path("results") / "budget_estimate.json")
    write_json(out, report)
    log.info("TOTAL measured-part GPU hours: %.2f (CPU %.2f); %d cell(s) unmeasured",
             total_gpu, total_cpu, len(missing))
    for k, v in blocks.items():
        log.info("  %-6s %s", k, json.dumps(v))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
