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


def params_hash(params: dict | None) -> str:
    """The hash used in the resume key; identical on both sides (re-audit RM-1)."""
    return hashlib.sha256(
        json.dumps(params or {}, sort_keys=True).encode()).hexdigest()[:16]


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
        # design 10.2 item 4 (revision 8, J1): which epoch-budget rule produced the run.
        # The R6 block is re-run at the full 150-epoch budget with early stopping
        # disabled while the four patience-stopped runs STAY on disk and are printed
        # beside the new ones (design 10.2 item 5 / 8.5.3's honest-reporting rule), so
        # the mode has to be part of the cell identity below -- otherwise deduplication
        # keeps the later run and silently deletes the row it is meant to be compared
        # with. Every pre-existing run reads "early_stopping", so nothing else moves.
        "training_budget_mode": (meta.get("training_budget_mode")
                                 or (meta.get("cost") or {}).get(
                                     "training_budget_mode") or "early_stopping"),
        "parallel_workers": meta.get("parallel_workers"),
    }
    cfg = _config_of(run_dir)
    git = cfg.get("git") or {}
    row["git_commit"] = git.get("commit")
    row["git_dirty"] = git.get("dirty")
    row["manifest_sha256"] = (cfg.get("manifest") or {}).get("sha256")
    row["params_hash"] = params_hash(cfg.get("params"))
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
    # re-audit RM-8: the validation-side reference levels, so "this model learned
    # nothing" is a column rather than something found by reading train_log.csv
    vref = cost.get("val_reference_levels") or {}
    row["val_mse"] = cost.get("val_mse")
    row["val_const_floor_mse"] = vref.get("const_predictor_mse")
    row["val_noise_floor_mse"] = (vref.get("noise_floor") or {}).get("mse_floor")
    row["beats_constant_on_val"] = cost.get("beats_constant_on_val")
    row["best_epoch_is_first"] = cost.get("best_epoch_is_first")
    row["train_mse_still_falling"] = cost.get("train_mse_still_falling")
    # design 8.4.1: the quarantine flag decided at run time
    row["training_failure"] = bool(cost.get("training_failure"))
    row["training_failure_reasons"] = ";".join(
        cost.get("training_failure_reasons") or [])
    # re-audit RM-9: the magnitude of the checkpoint-selection mismatch
    sel = cost.get("selection_sensitivity") or {}
    row["mse_last_epoch"] = sel.get("test_mse_last_epoch")
    row["val_mse_last_epoch"] = sel.get("val_mse_last_epoch")
    # RC-2 / MAJOR-8 provenance
    hpo = meta.get("hpo_cell") or {}
    row["n_trials_complete"] = hpo.get("n_trials_complete")
    # with ASHA a pruned trial is a SPENT trial (design 6.4 items 1 and 4), so the
    # "complete" count alone reads like a short budget: the slice showed 6/12 for a
    # cell that spent all 12. Both are carried.
    row["n_trials_spent"] = hpo.get("n_trials_spent")
    row["n_trials_pruned"] = hpo.get("n_trials_pruned")
    row["n_trials_target"] = hpo.get("n_trials_target")
    row["hpo_budget_equal"] = hpo.get("budget_equal")
    row["is_tuning_fold"] = meta.get("is_tuning_fold")
    row["train_seconds"] = cost.get("train_seconds")
    row["n_parameters"] = cost.get("n_parameters")
    row["best_epoch"] = cost.get("best_epoch")
    row["epochs_run"] = cost.get("epochs_run")
    row["max_allocated_gb"] = cost.get("max_allocated_gb")
    row["peak_working_set_gb"] = cost.get("peak_working_set_gb")
    row["rf_fallback_used"] = ((cost.get("learner_info") or {}).get("fallback_used"))
    return row


# re-audit RM-6: `quick` MUST be part of the identity of a cell, otherwise a later
# _QUICK smoke run wins `group_by(...).last()` and silently evicts a real result.
CELL_KEYS = ["dataset", "regime", "fold", "setting", "arm", "split", "quick",
             # design 10.2 item 4: a fixed-budget R6 run and the patience-stopped run it
             # is printed beside are two results of one (dataset, regime, fold,
             # setting), not a re-run of the same one
             "training_budget_mode"]

# Settings that have no hyperparameters at all (design 8.3 analytic references). They
# are legitimately stamped params_source="default" and must never make the
# hyperparameter-provenance check fire (re-audit RC-1).
NO_HPO_SETTINGS = {"Z1_constant", "Z2_nn_copy"}
# Provenance strings that are NOT a clean equal-budget HPO selection (re-audit RC-2).
DEGRADED_HPO_SOURCES = {"hpo_short", "hpo_quick", "hpo_failed_trials", "default",
                        "explicit", "measurement"}


def collect_runs(run_root: Path | None = None, include_quick: bool = False,
                 deduplicate: bool = True, include_measure: bool = False,
                 include_verify: bool = False) -> pl.DataFrame:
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
        # hardware-measurement and pipeline-verification runs are permanent and
        # citable but are NOT grid results, so they stay out of the tables unless
        # asked for explicitly
        if "_MEASURE" in name and not include_measure:
            continue
        if "_VERIFY" in name and not include_verify:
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
                 params_hash: str | None = None,
                 ignore_commit: bool = False) -> bool:
    """A cell counts as done only if its provenance still matches (MAJOR-2).

    `ignore_commit` is what `--allow-mixed-commits` means for the resume index, and
    without it that flag was half a flag: the mixed-commit GATE let the batch start,
    then this check called every run from the previous commit stale and the runner
    silently retrained the whole block. Measured on 2026-12-14: committing an
    aggregation-only fix (G5) moved HEAD, and `--blocks kiba_deep
    --allow-mixed-commits` began retraining kiba/random -- 30 runs, about 9 GPU h --
    when 5 were wanted, and left duplicate runs of the same cell at two commits, which
    is itself a provenance hazard. The two checks that bear on the NUMBERS,
    `manifest_sha256` (the split) and `params_hash` (the hyperparameters), are never
    relaxed, so a run whose inputs changed is still redone. The caller is responsible
    for having verified that the commits differ in nothing that affects training; the
    per-row `git_commit` and the grid's `n_commits` keep that auditable afterwards.
    """
    rec = done.get(tuple(key))
    if rec is None:
        return False
    checks = [(manifest_sha256, rec.get("manifest_sha256")),
              (params_hash, rec.get("params_hash"))]
    if not ignore_commit:
        checks.append((git_commit, rec.get("git_commit")))
    for want, got in checks:
        if want is not None and got is not None and want != got:
            return False
    return True


# design 10.2 item 4: `training_budget_mode` belongs here too. Without it the fixed
# budget R6 run and the patience-stopped one would form a single 2-fold "cell", and a
# flagged single run -- a MAJORITY of its own one-run cell today, hence no mean -- would
# be downgraded to a published minority flag by the mere presence of its neighbour. The
# quarantine gate must not be weakened by the side-by-side reporting of item 5.
CELL_GROUP = ["dataset", "regime", "arm", "setting", "split", "training_budget_mode"]


QUARANTINE_STATUSES = ("clean", "flagged_minority", "quarantined_majority")


def quarantine(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """design 8.4.1 "Granularity" (revision 6, G5): the THREE-WAY cell-level rule.

    Flags are computed per run (i.e. per fold) by `train.py`; this function decides
    what the *cell* publishes, with `n = _n_folds_present` folds and `k` of them
    flagged:

    | k == 0                  | `clean`                -> the normal n-fold mean +- SD |
    | 1 <= k <= floor(n / 2)  | `flagged_minority`     -> the **all-folds** mean +- SD
                                                          (flagged folds INCLUDED),
                                                          plus `n_folds_flagged`, the
                                                          per-fold values and a
                                                          footnote naming the folds   |
    | k >  floor(n / 2)       | `quarantined_majority` -> **no mean at all**           |

    audit A3-C2 (the defect this rule answers): an earlier per-fold version filtered
    rows and `main_table` then averaged whatever survived. The criterion (`val MSE`
    against the validation floor) is monotonically related to the cell's own error, so
    dropping the folds on the wrong side of that threshold and averaging the rest is
    selection on the outcome -- measured damage: an honest five-fold mean of 0.6600
    published as 0.5000, a 24 % optimistic bias. G5's answer is to average **all**
    folds of a minority-flagged cell, never the survivors.

    audit 5 item C1 (the defect fixed here): the replacement used
    `training_failure.any()`, so a single flagged fold deleted the whole cell. That is
    stricter than the protocol it cited and it deleted two cells -- `davis/colddrug
    M3_mlp` and `davis/colddrug C1a_rf_ecfp`, both 2 of 5 -- that G5 requires
    published (and that 7.3.2 names explicitly).

    Returns `(ok, bad)`:
      * `ok`  = every row of every `clean` or `flagged_minority` cell, carrying the new
        columns `n_folds_flagged` and `quarantine_status`. A survivors-only subset of a
        cell can never be produced: rows are kept or dropped a whole cell at a time.
      * `bad` = every row (not only the flagged ones) of every cell with k >= 1, i.e.
        the unchanged content of `results/training_failures.csv`, with the cell's
        `quarantine_status` added so minority and majority cells are distinguishable.
    """
    if df.is_empty() or "training_failure" not in df.columns:
        return df, df.head(0)
    # `arm` is null for every main-grid row, and a null key never matches itself in a
    # join, so the cell key is built on a filled copy
    if "training_budget_mode" not in df.columns:
        # a frame assembled by hand (or by a pre-10.2 run) has one budget rule
        df = df.with_columns(pl.lit("early_stopping").alias("training_budget_mode"))
    keyed = df.with_columns(pl.col("training_failure").fill_null(False),
                            pl.col("arm").fill_null("-").alias("_arm"),
                            pl.col("training_budget_mode")
                              .fill_null("early_stopping"))
    group = [c if c != "arm" else "_arm" for c in CELL_GROUP]
    flagged = (keyed.group_by(group)
                    .agg(pl.col("training_failure").sum().alias("_n_failed_folds"),
                         pl.len().alias("_n_folds_present"))
                    # floor(n / 2) is G5's minority bound: with n = 5 it is 2, so 2 of 5
                    # is a minority (published) and 3 of 5 a majority (not published);
                    # with n = 3 it is 1, so 2 of 3 is already a majority.
                    .with_columns((pl.col("_n_folds_present") // 2)
                                  .alias("_minority_max"))
                    .with_columns(
                        pl.when(pl.col("_n_failed_folds") == 0)
                          .then(pl.lit("clean"))
                          .when(pl.col("_n_failed_folds") <= pl.col("_minority_max"))
                          .then(pl.lit("flagged_minority"))
                          .otherwise(pl.lit("quarantined_majority"))
                          .alias("_status"))
                    .drop("_minority_max"))
    joined = keyed.join(flagged, on=group, how="left").drop("_arm")
    ok = (joined.filter(pl.col("_status") != "quarantined_majority")
                .rename({"_n_failed_folds": "n_folds_flagged",
                         "_status": "quarantine_status"})
                .drop("_n_folds_present"))
    bad = (joined.filter(pl.col("_n_failed_folds") > 0)
                 .rename({"_n_failed_folds": "n_failed_folds_in_cell",
                          "_n_folds_present": "n_folds_present_in_cell",
                          "_status": "quarantine_status"}))
    return ok, bad


def main_table(df: pl.DataFrame) -> pl.DataFrame:
    """mean +- SD over folds (design 1/7: the paper's main table skeleton).

    design 8.4.1 / G5: a majority-quarantined cell has no row here at all; a
    minority-flagged cell has a row whose mean +- SD covers **every** fold, flagged
    folds included, and carries `n_folds_flagged`, `flagged_folds` (for the mandatory
    footnote) and `quarantine_status`. Averaging only the surviving folds is
    structurally impossible: `quarantine()` keeps or drops a cell as a whole.
    """
    df, _ = quarantine(df)
    if df.is_empty():
        return df
    keys = ["dataset", "regime", "arm", "setting", "split", "quick", "params_source",
            # design 10.2 item 4: the two R6 figure sets are printed SIDE BY SIDE, so
            # the budget rule is a key here too -- averaging a patience-stopped run with
            # a fixed-budget run of the same cell would invent a third number
            "training_budget_mode"]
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
        # re-audit RM-2: a dirty-tree row must be visible in the published table
        pl.col("git_dirty").any().alias("any_dirty"),
        # re-audit RC-2: the degree of any equal-budget violation, not just its name
        pl.col("n_trials_complete").min().alias("hpo_trials_complete_min"),
        pl.col("n_trials_spent").min().alias("hpo_trials_spent_min"),
        pl.col("n_trials_target").max().alias("hpo_trials_target"),
        # re-audit RM-8: did the model beat mean(y_train) on its OWN validation set?
        pl.col("beats_constant_on_val").all().alias("all_folds_beat_constant_on_val"),
        pl.col("best_epoch_is_first").any().alias("any_fold_best_epoch_is_first"),
        # MAJOR-8: fold 0 is also the tuning fold, so the mean mixes one fold that
        # carries a selection advantage with four that do not
        pl.col("is_tuning_fold").any().alias("includes_tuning_fold"),
        pl.col("run_id").sort().str.join(";").alias("run_ids"),
    ]
    if "quarantine_status" in df.columns:
        # design 8.4.1 G5: the flag count, the flagged fold ids (the footnote the rule
        # requires) and the cell's status travel into the published table itself, so a
        # minority-flagged mean can never be read as a clean one.
        agg_cols += [
            pl.col("n_folds_flagged").max().alias("n_folds_flagged"),
            pl.col("fold").filter(pl.col("training_failure")).sort()
              .cast(pl.String).str.join(",").alias("flagged_folds"),
            pl.col("quarantine_status").max().alias("quarantine_status"),
        ]
    return df.group_by(keys).agg(agg_cols).sort(keys)


def check_table_integrity(df: pl.DataFrame, splits_dir: Path | None = None,
                          allow_dirty_rows: bool = False) -> dict:
    """audit MAJOR-1: uniqueness, completeness and no mixing. Raises on violation.

    re-audit RC-1: the hyperparameter-provenance check is **per
    `(dataset, regime, setting)`** and **exempts the settings that have no
    hyperparameters at all**. The previous table-wide version aborted on the normal
    full grid, because `Z1_constant`/`Z2_nn_copy` are legitimately `"default"` while
    the seven tunable settings are `"hpo"` -- i.e. it made the paper's only
    deliverable impossible to build and then advised deleting the two mandatory
    design 8.3 reference baselines.

    re-audit RC-2: a degraded selection (`hpo_short` / `hpo_quick` from
    `--allow-untuned`) mixed with a clean `hpo` inside one setting is also refused.

    re-audit RM-2: a row produced on a dirty tree (`--allow-dirty`) can no longer
    enter a published table silently.
    """
    import data as datamod

    problems: list[str] = []
    dupes = (df.group_by(CELL_KEYS).agg(pl.len().alias("n")).filter(pl.col("n") > 1))
    if dupes.height:
        problems.append(f"{dupes.height} duplicated cell(s) after deduplication: "
                        f"{dupes.head(5).to_dicts()}")

    # --- quick/full is still a table-wide property: a smoke row may never sit in a
    #     table with real rows, whatever the setting
    qvals = sorted({v for v in df["quick"].to_list() if v is not None})
    if len(qvals) > 1:
        problems.append(
            "the table mixes quick (smoke) rows with full rows: a 1-epoch subsample "
            "value may not share a table with a real one. Aggregate them separately.")

    # --- hyperparameter provenance: WITHIN each (dataset, regime, setting)
    per_setting = []
    for r in (df.group_by(["dataset", "regime", "setting"])
                .agg(pl.col("params_source").unique().alias("sources"))
                .iter_rows(named=True)):
        srcs = sorted({s for s in r["sources"] if s is not None})
        entry = {"dataset": r["dataset"], "regime": r["regime"],
                 "setting": r["setting"], "params_sources": srcs}
        per_setting.append(entry)
        if r["setting"] in NO_HPO_SETTINGS:
            continue                      # no hyperparameters -> nothing to compare
        if len(srcs) > 1:
            problems.append(
                f"{r['dataset']}/{r['regime']}/{r['setting']} mixes hyperparameter "
                f"provenance {srcs} across its folds: design 6 requires one equal "
                "tuning budget per setting. Re-run the odd folds at the same "
                "provenance.")
        degraded = sorted(set(srcs) & DEGRADED_HPO_SOURCES)
        if degraded:
            entry["degraded"] = degraded

    # --- re-audit RM-2: dirty-tree rows
    dirty_rows = df.filter(pl.col("git_dirty") == True)      # noqa: E712
    if dirty_rows.height and not allow_dirty_rows:
        problems.append(
            f"{dirty_rows.height} row(s) were produced on a DIRTY working tree "
            f"({dirty_rows['run_id'].to_list()[:4]}): those results cannot be "
            "attributed to a code version (design 9.6), so they may not enter a "
            "published table. Re-run them from a clean tree, or pass "
            "--allow-dirty-rows if this table is explicitly a debug artefact.")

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
    # audit A3-C2: a partial cell must be REFUSED, not noted. A mean over a subset of
    # folds chosen by an outcome-correlated criterion is exactly what the quarantine
    # must never produce; an incomplete cell is either still running (so aggregate
    # later) or quarantined (so it must not appear at all).
    if incomplete:
        problems.append(
            f"{len(incomplete)} surviving cell(s) have fewer folds than their "
            f"manifest prescribes, e.g. {incomplete[:3]}. design 8.4.1 / audit A3-C2: "
            "a published mean +- SD must cover every fold of the cell. Finish the "
            "missing folds, or quarantine the whole cell.")
    # re-audit RM-8: cells where the model may have learned nothing. Not an abort --
    # "everything collapses" is a permitted conclusion (design 8.4) -- but it must be
    # impossible to overlook, which is why the offenders are listed here by name.
    suspicious = []
    if "beats_constant_on_val" in df.columns:
        bad = df.filter((pl.col("beats_constant_on_val") == False)             # noqa: E712
                        | (pl.col("best_epoch_is_first") == True))             # noqa: E712
        suspicious = bad.select(["run_id", "dataset", "regime", "setting", "arm",
                                 "fold", "val_mse", "val_const_floor_mse",
                                 "beats_constant_on_val", "best_epoch_is_first"]
                                ).to_dicts()

    ok, failed = quarantine(df)
    rep = {"n_rows": df.height, "commits": commits, "n_commits": len(commits),
           "incomplete_cells": incomplete,
           # design 8.4.1: quarantined rows, named, with their reasons
           # design 8.4.1 at CELL granularity: rows removed, and the cells they belong to
           "n_training_failure_rows": int(failed.height),
           "n_quarantined_cells": (
               int(failed.select(CELL_GROUP).unique().height) if failed.height else 0),
           # design 8.4.1 G5 (audit 5 C1): a cell with 1..floor(n/2) flagged folds is
           # still PUBLISHED, as its all-folds mean; only a majority-flagged cell has
           # no mean. Both kinds appear below -- the `quarantine_status` field is what
           # separates them, and the two counts beneath make the split explicit.
           "quarantined_cells": (
               failed.group_by(CELL_GROUP).agg(
                   pl.col("n_failed_folds_in_cell").max().alias("n_failed_folds"),
                   pl.col("n_folds_present_in_cell").max().alias("n_folds_present"),
                   pl.col("fold").sort().cast(pl.String).str.join(",").alias("folds"),
                   pl.col("run_id").sort().str.join(";").alias("run_ids"),
                   pl.col("quarantine_status").max().alias("quarantine_status"),
               ).to_dicts() if failed.height else []),
           "n_minority_flagged_cells": (
               int(failed.filter(pl.col("quarantine_status") == "flagged_minority")
                         .select(CELL_GROUP).unique().height) if failed.height else 0),
           "n_majority_quarantined_cells": (
               int(failed.filter(pl.col("quarantine_status") == "quarantined_majority")
                         .select(CELL_GROUP).unique().height) if failed.height else 0),
           "quarantine_rule": (
               "design.md 8.4.1 Granularity (revision 6, G5): k == 0 -> normal mean; "
               "1 <= k <= floor(n/2) -> ALL-FOLDS mean + n_folds_flagged + per-fold "
               "values + footnote (flagged folds included, survivors are never "
               "averaged alone); k > floor(n/2) -> no mean at all."),
           "training_failures": (failed.select(
               ["run_id", "dataset", "regime", "setting", "arm", "fold", "val_mse",
                "val_const_floor_mse", "training_failure_reasons",
                "n_failed_folds_in_cell"]).to_dicts()
               if failed.height else []),
           "params_source_per_setting": per_setting,
           "n_dirty_rows": int(dirty_rows.height),
           "dirty_run_ids": dirty_rows["run_id"].to_list(),
           "cells_not_beating_the_constant_predictor_on_val": suspicious,
           "problems": problems}
    if problems:
        raise SystemExit("ABORT: aggregation integrity check failed:\n - "
                         + "\n - ".join(problems))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate all runs (design 9.6).")
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--include-quick", action="store_true")
    ap.add_argument("--include-verify", action="store_true",
                    help="include the permanent _VERIFY pipeline-check runs")
    ap.add_argument("--include-measure", action="store_true",
                    help="include the _MEASURE hardware-calibration runs")
    ap.add_argument("--allow-dirty-rows", action="store_true",
                    help="DEBUG artefact: permit rows produced on a dirty git tree")
    ap.add_argument("--splits-dir", type=Path, default=None)
    a = ap.parse_args(argv)

    res = Path(a.results_dir or repo_path("results"))
    res.mkdir(parents=True, exist_ok=True)
    df = collect_runs(a.run_root, include_quick=a.include_quick,
                      include_measure=a.include_measure,
                      include_verify=a.include_verify)
    if df.is_empty():
        print("no runs found -- nothing aggregated (this is not an error before the "
              "first run)")
        return 0
    integrity = check_table_integrity(df, a.splits_dir, a.allow_dirty_rows)
    integrity["duplicates"] = duplicate_report(a.run_root, a.include_quick)
    integrity["provenance"] = run_provenance(a.run_root)
    if integrity["n_training_failure_rows"]:
        _, failed = quarantine(df)
        failed.write_csv(res / "training_failures.csv")
        print(f"design 8.4.1 G5: {integrity['n_quarantined_cells']} cell(s) carry at "
              f"least one flagged fold ({integrity['n_training_failure_rows']} run(s), "
              f"including every fold of those cells) -- of these "
              f"{integrity['n_minority_flagged_cells']} are MINORITY-flagged and are "
              f"published in main_table.csv as their ALL-FOLDS mean with "
              f"n_folds_flagged, and {integrity['n_majority_quarantined_cells']} are "
              f"MAJORITY-quarantined and publish no mean at all. Detail in "
              f"{res / 'training_failures.csv'}")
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
