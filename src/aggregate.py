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
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

from utils import CFG, repo_path

FLAT_METRICS = ["n", "mse", "rmse", "mae", "ci", "kendall_tau_b", "pearson",
                "spearman", "rm2", "r2", "r0_2", "pred_std", "y_mean", "pred_mean"]


def _config_of(run_dir: Path) -> dict:
    p = Path(run_dir) / "config.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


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
        # audit MAJOR-1: the flag travels with the row into every table, so a smoke
        # value can never masquerade as a result
        "quick": bool("_QUICK" in run_dir.name or meta.get("quick_mode")),
        "measurement": "_MEASURE" in run_dir.name,
        "params_source": meta.get("params_source"),
        "parallel_workers": meta.get("parallel_workers"),
    }
    cfg = _config_of(run_dir)
    git = cfg.get("git") or {}
    row["git_commit"] = git.get("commit")
    row["git_dirty"] = git.get("dirty")
    row["manifest_sha256"] = (cfg.get("manifest") or {}).get("sha256")
    row["params_hash"] = hashlib.sha256(
        json.dumps(cfg.get("params") or {}, sort_keys=True).encode()).hexdigest()[:16]
    row["started"] = (cfg.get("env") or {}).get("timestamp")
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


CELL_KEYS = ["dataset", "regime", "fold", "setting", "arm", "split"]


def collect_runs(run_root: Path | None = None, include_quick: bool = False,
                 deduplicate: bool = True) -> pl.DataFrame:
    """One row per (run, evaluated split).

    audit MAJOR-1: if a cell was run twice (a crash-and-restart, a manual `train.py`,
    a re-run after `--allow-dirty`) the naive glob would count both and compute
    mean +- SD over the wrong `n`. With `deduplicate=True` the LATEST run of each cell
    wins and the discarded run-ids are reported by `duplicate_report()`.
    """
    root = Path(run_root or repo_path("runs"))
    rows = []
    for mpath in sorted(root.glob("*/metrics.json")):
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        name = mpath.parent.name
        if "_MEASURE" in name:          # hardware-measurement runs are never results
            continue
        if not include_quick and "_QUICK" in name:
            continue
        for split, block in (meta.get("metrics", {}) or {}).items():
            rows.append(_row_from(mpath.parent, meta, split, block))
    df = pl.DataFrame(rows) if rows else pl.DataFrame()
    if df.is_empty() or not deduplicate:
        return df
    return (df.sort(["run_id"])
              .group_by(CELL_KEYS, maintain_order=True).last()
              .sort(CELL_KEYS))


def duplicate_report(run_root: Path | None = None,
                     include_quick: bool = False) -> dict:
    raw = collect_runs(run_root, include_quick, deduplicate=False)
    if raw.is_empty():
        return {"n_duplicate_cells": 0, "duplicates": []}
    dup = (raw.group_by(CELL_KEYS)
              .agg(pl.col("run_id").sort().alias("run_ids"), pl.len().alias("n"))
              .filter(pl.col("n") > 1))
    return {"n_duplicate_cells": dup.height,
            "duplicates": dup.to_dicts(),
            "policy": "the lexicographically last run_id (= latest timestamp) is kept"}


def run_provenance(run_root: Path | None = None) -> dict:
    """Commits / manifest hashes / parameter sources present in runs/ (MAJOR-2)."""
    df = collect_runs(run_root, include_quick=False)
    if df.is_empty():
        return {"commits": [], "manifest_sha256": [], "params_sources": [],
                "n_runs": 0}
    return {
        "commits": sorted({c for c in df["git_commit"].to_list() if c}),
        "manifest_sha256": sorted({m for m in df["manifest_sha256"].to_list() if m}),
        "params_sources": sorted({s for s in df["params_source"].to_list() if s}),
        "n_runs": int(df["run_id"].n_unique()),
        "any_dirty": bool(any(df["git_dirty"].to_list())),
    }


def completed_cells(run_root: Path | None = None) -> dict:
    """Resume index: cell -> provenance of the run that already covers it.

    audit MAJOR-2: the key alone (dataset, regime, fold, setting, arm) cannot tell a
    stale run from a current one, so the git commit, the manifest SHA-256 and a hash
    of the resolved hyperparameters are carried alongside and checked by
    `cell_is_done`.
    """
    df = collect_runs(run_root)
    if df.is_empty():
        return {}
    out = {}
    for r in df.filter(pl.col("split") == "test").iter_rows(named=True):
        out[(r["dataset"], r["regime"], int(r["fold"]), r["setting"], r["arm"])] = {
            "run_id": r["run_id"], "git_commit": r["git_commit"],
            "manifest_sha256": r["manifest_sha256"], "params_hash": r["params_hash"],
            "params_source": r["params_source"], "dirty": r["git_dirty"],
        }
    return out


def cell_is_done(done: dict, key: tuple, git_commit: str | None = None,
                 manifest_sha256: str | None = None,
                 params_hash: str | None = None) -> bool:
    """A cell counts as done only if its provenance still matches (MAJOR-2)."""
    rec = done.get(tuple(key))
    if rec is None:
        return False
    for want, got in ((git_commit, rec.get("git_commit")),
                      (manifest_sha256, rec.get("manifest_sha256")),
                      (params_hash, rec.get("params_hash"))):
        if want is not None and got is not None and want != got:
            return False
    return True


def main_table(df: pl.DataFrame) -> pl.DataFrame:
    """mean +- SD over folds (design 1/7: the paper's main table skeleton)."""
    if df.is_empty():
        return df
    keys = ["dataset", "regime", "arm", "setting", "split", "quick", "params_source"]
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
        pl.col("fold").sort().cast(pl.String).str.join(",").alias("folds"),
        pl.col("train_seconds").mean().alias("train_seconds_mean"),
        pl.col("n_parameters").max().alias("n_parameters"),
        pl.col("git_commit").n_unique().alias("n_commits"),
        pl.col("run_id").sort().str.join(";").alias("run_ids"),
    ]
    return df.group_by(keys).agg(agg_cols).sort(keys)


def check_table_integrity(df: pl.DataFrame, splits_dir: Path | None = None) -> dict:
    """audit MAJOR-1: uniqueness, completeness and no mixing. Raises on violation."""
    import data as datamod

    problems: list[str] = []
    dupes = (df.group_by(CELL_KEYS).agg(pl.len().alias("n")).filter(pl.col("n") > 1))
    if dupes.height:
        problems.append(f"{dupes.height} duplicated cell(s) after deduplication: "
                        f"{dupes.head(5).to_dicts()}")
    for col, label in (("quick", "quick/full"), ("params_source", "hyperparameter")):
        vals = sorted({v for v in df[col].to_list() if v is not None})
        if len(vals) > 1:
            problems.append(
                f"the table mixes {label} provenance {vals}: design 6 / audit MAJOR-1 "
                "forbid one table containing both. Separate them or purge the "
                "unwanted runs.")
    commits = sorted({c for c in df["git_commit"].to_list() if c})
    expected = {}
    for (ds, regime) in {(r["dataset"], r["regime"]) for r in df.iter_rows(named=True)}:
        try:
            expected[(ds, regime)] = len(datamod.fold_ids(ds, regime, splits_dir))
        except Exception:
            expected[(ds, regime)] = None
    incomplete = []
    for r in main_table(df).iter_rows(named=True):
        want = expected.get((r["dataset"], r["regime"]))
        if want is not None and r["n_folds"] != want:
            incomplete.append({"dataset": r["dataset"], "regime": r["regime"],
                               "setting": r["setting"], "arm": r["arm"],
                               "n_folds": r["n_folds"], "expected": want})
    rep = {"n_rows": df.height, "commits": commits, "n_commits": len(commits),
           "incomplete_cells": incomplete, "problems": problems}
    if problems:
        raise SystemExit("ABORT: aggregation integrity check failed:\n - "
                         + "\n - ".join(problems))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate all runs (design 9.6).")
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--include-quick", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    a = ap.parse_args(argv)

    res = Path(a.results_dir or repo_path("results"))
    res.mkdir(parents=True, exist_ok=True)
    df = collect_runs(a.run_root, include_quick=a.include_quick)
    if df.is_empty():
        print("no runs found -- nothing aggregated (this is not an error before the "
              "first run)")
        return 0
    integrity = check_table_integrity(df, a.splits_dir)
    integrity["duplicates"] = duplicate_report(a.run_root, a.include_quick)
    integrity["provenance"] = run_provenance(a.run_root)
    (res / "aggregate_integrity.json").write_text(
        json.dumps(integrity, indent=2, default=str), encoding="utf-8")
    if integrity["incomplete_cells"]:
        print(f"NOTE: {len(integrity['incomplete_cells'])} cell(s) do not yet have the "
              "manifest's full fold count -- see results/aggregate_integrity.json")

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
    print(mt.select(["dataset", "regime", "setting", "split", "quick", "params_source",
                     "mse_mean", "mse_sd", "const_floor_mse_mean",
                     "noise_floor_mse_mean", "ci_mean", "n_folds"]).head(30))
    return 0


if __name__ == "__main__":
    sys.exit(main())
