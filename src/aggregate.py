"""
aggregate.py -- the SINGLE aggregation point (design.md 9.6, hand-off 11).

One script globs runs/*/metrics.json and produces
    results/all_runs.parquet     one row per (run-id, evaluated split)
    results/main_table.csv       mean +- SD over folds per (dataset, regime, setting)
    results/per_fold.csv         every individual fold value (design 10/R5: never
                                 report mean +- SD alone for Davis cold-drug)
Every row carries its run-id, so every number that reaches the manuscript is
traceable to one run (system rule 2 / checklist "every number auto-generated").

It also exposes `completed_cells()`, which the runners use to skip work that is
already on disk -- the resume mechanism for long unattended batches.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from utils import CFG, repo_path

FLAT_METRICS = ["n", "mse", "rmse", "mae", "ci", "kendall_tau_b", "pearson",
                "spearman", "rm2", "r2", "r0_2", "pred_std", "y_mean", "pred_mean"]


def _row_from(run_dir: Path, meta: dict, split: str, block: dict) -> dict:
    g = block.get("global", {})
    row = {
        "run_id": meta["run_id"],
        "run_dir": run_dir.name,
        "dataset": meta["dataset"],
        "regime": meta["regime"],
        "fold": int(meta["fold"]),
        "setting": meta["setting"],
        "arm": meta.get("arm"),            # design 8.2.1: cold / warm (A5 runs only)
        "split": split,
        "quick": "_QUICK" in run_dir.name,
    }
    # design 11.0: MANDATORY, not optional -- every MSE is printed next to the
    # constant-predictor MSE of the SAME evaluation set and the design 2.5 noise floor
    ref = block.get("reference_levels")
    if not ref:
        raise SystemExit(
            f"ABORT: {run_dir.name} split {split!r} has no `reference_levels` block. "
            "design 11.0 makes the constant-predictor floor and the noise floor "
            "mandatory columns next to every MSE; a run produced before they were "
            "implemented cannot be aggregated. Re-run it (or move it out of runs/).")
    row["const_floor_mse"] = ref["const_predictor_mse"]
    row["const_floor_best_mse"] = ref["const_predictor_best_mse"]
    row["noise_floor_mse"] = ref["noise_floor"]["mse_floor"]
    row["noise_floor_pairs_in_multi_cells"] = ref["noise_floor"]["n_pairs_in_multi_cells"]
    row["ci_ceiling"] = ref["ci_ceiling"]["ci_ceiling"]
    for k in FLAT_METRICS:
        row[k] = g.get(k)
    ci = g.get("ci_components", {}) or {}
    row["ci_Z"] = ci.get("Z")
    row["ci_tied_pred"] = ci.get("tied_pred")
    row["ci_pairs_tied_label"] = ci.get("n_pairs_tied_label")
    nc = block.get("noncensored", {})
    row["mse_noncensored"] = nc.get("mse")
    row["ci_noncensored"] = nc.get("ci")
    row["n_noncensored"] = nc.get("n")
    for scope in ("per_target", "per_drug"):
        s = (block.get(scope, {}) or {}).get("summary", {})
        for metric in ("ci", "spearman", "mse"):
            row[f"{scope}_{metric}_median"] = (s.get(metric, {}) or {}).get("median")
    cost = meta.get("cost", {}) or {}
    row["train_seconds"] = cost.get("train_seconds")
    row["n_parameters"] = cost.get("n_parameters")
    row["best_epoch"] = cost.get("best_epoch")
    row["epochs_run"] = cost.get("epochs_run")
    row["max_allocated_gb"] = cost.get("max_allocated_gb")
    row["peak_working_set_gb"] = cost.get("peak_working_set_gb")
    row["rf_fallback_used"] = ((cost.get("learner_info") or {}).get("fallback_used"))
    return row


def collect_runs(run_root: Path | None = None, include_quick: bool = False) -> pl.DataFrame:
    root = Path(run_root or repo_path("runs"))
    rows = []
    for mpath in sorted(root.glob("*/metrics.json")):
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not include_quick and "_QUICK" in mpath.parent.name:
            continue
        for split, block in (meta.get("metrics", {}) or {}).items():
            rows.append(_row_from(mpath.parent, meta, split, block))
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def completed_cells(run_root: Path | None = None) -> set[tuple]:
    """(dataset, regime, fold, setting, arm) tuples that already have a metrics.json.

    `arm` is None for every non-A5 run, so the main grid uses 5-tuples ending in None.
    """
    df = collect_runs(run_root)
    if df.is_empty():
        return set()
    return {
        (r["dataset"], r["regime"], int(r["fold"]), r["setting"], r["arm"])
        for r in df.filter(pl.col("split") == "test").iter_rows(named=True)
    }


def main_table(df: pl.DataFrame) -> pl.DataFrame:
    """mean +- SD over folds (design 1/7: the paper's main table skeleton)."""
    if df.is_empty():
        return df
    keys = ["dataset", "regime", "arm", "setting", "split"]
    agg_cols = []
    for m in ["mse", "ci", "pearson", "spearman", "kendall_tau_b", "rm2", "mae",
              "mse_noncensored",
              # design 11.0: these two travel with every MSE in every table
              "const_floor_mse", "noise_floor_mse", "ci_ceiling"]:
        agg_cols += [
            pl.col(m).mean().alias(f"{m}_mean"),
            pl.col(m).std(ddof=1).alias(f"{m}_sd"),
        ]
    agg_cols += [
        pl.len().alias("n_folds"),
        pl.col("train_seconds").mean().alias("train_seconds_mean"),
        pl.col("n_parameters").max().alias("n_parameters"),
        pl.col("run_id").sort().str.join(";").alias("run_ids"),
    ]
    return df.group_by(keys).agg(agg_cols).sort(keys)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate all runs (design 9.6).")
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--include-quick", action="store_true")
    a = ap.parse_args(argv)

    res = Path(a.results_dir or repo_path("results"))
    res.mkdir(parents=True, exist_ok=True)
    df = collect_runs(a.run_root, include_quick=a.include_quick)
    if df.is_empty():
        print("no runs found -- nothing aggregated (this is not an error before the "
              "first run)")
        return 0
    df.write_parquet(res / "all_runs.parquet", compression="zstd")
    df.sort(["dataset", "regime", "setting", "fold", "split"]).write_csv(res / "per_fold.csv")
    mt = main_table(df)
    mt.write_csv(res / "main_table.csv")

    # design 2.3 item 3 / 2.5: the duplicate-input leakage of the random split goes to
    # Limitations, so it is carried into the aggregated outputs rather than left in a
    # separate file nobody opens.
    nc_path = res / "noise_ceiling.json"
    if nc_path.is_file():
        nc = json.loads(nc_path.read_text(encoding="utf-8"))
        summary = {
            "design_ref": "design.md 2.3 item 3, 2.5, 11.0",
            "per_dataset": {
                ds: {
                    "n_pairs_in_multi_measurement_cells":
                        v["n_pairs_in_multi_cells"],
                    "pct_pairs_in_multi_measurement_cells":
                        v["pct_pairs_in_multi_cells"],
                    "mse_floor_all_pairs": v["mse_floor_all_pairs"],
                    "const_predictor_mse_all_pairs": v["const_predictor_mse_all_pairs"],
                    "random_split_straddling_per_fold":
                        nc.get("random_split_straddling", {}).get(ds, {}).get("per_fold"),
                } for ds, v in nc["datasets"].items()
            },
        }
        (res / "duplicate_input_leakage.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
    else:
        print("NOTE: results/noise_ceiling.json not found -- run "
              "`python noise_ceiling.py` so the Limitations numbers exist "
              "(design 12 hand-off 8b).")

    print(f"{df.height} rows from {df['run_id'].n_unique()} runs -> {res}")
    print(mt.select(["dataset", "regime", "setting", "split", "mse_mean", "mse_sd",
                     "const_floor_mse_mean", "noise_floor_mse_mean",
                     "ci_mean", "n_folds"]).head(30))
    return 0


if __name__ == "__main__":
    sys.exit(main())
