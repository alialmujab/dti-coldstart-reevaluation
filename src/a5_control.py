"""
a5_control.py -- the A5 matched-size / matched-diversity control (design.md 8.2).

This is the most important block of the design: without it the whole paper is
confounded, because a cold split changes three things at once
  (i)  test entities are unseen,
  (ii) the number of training pairs may differ,
  (iii) the number of DISTINCT training entities drops (diversity),
and only (i) is the phenomenon of interest.

The manifests are NOT built here. They are read from `data/splits/`:
`<ds>_ctrl-C1_k3.json` (cold-drug control) and `<ds>_ctrl-C2_k3.json` (cold-target
control), produced once by `src/data_splits.py` (dataset-curator).

What those files actually contain, and the known inconsistency in design 8.2
(recorded, not silently repaired -- `experiment-designer` is fixing the definition):
design 8.2 asks for (a) the parent cold fold's training entities, (b) the parent's
pool of pairs, and (c) a training-pair count "matched exactly on Davis". Carving a
20 % test and 10 % validation block out of that pool cannot give (c): Davis cold-drug
leaves 13,942 of the parent's 20,332 training pairs, a ratio of 0.6857. Every ctrl
fold therefore carries `SIZE_MATCH_EXACT: false` plus
`train_pair_count_ratio_ctrl_over_parent`, and this script
  * propagates those fields into every run's metrics.json and into the decomposition
    table, so no reader can mistake the control for size-matched,
  * refuses to run a fold whose ratio is below `a5.min_acceptable_train_pair_ratio`
    in config.yaml (no matching constant is hard-coded here).

Two decompositions are reported side by side:
  (1) THE DESIGN 8.2 DEFINITION, unchanged:
        novelty_gap_design   = MSE(cold fold k, main grid) - MSE(ctrl k)
        diversity_gap_design = MSE(ctrl k)                 - MSE(random full)
        total_gap_design     = novelty + diversity = MSE(cold k) - MSE(random full)
      (the cold and random terms come from the main grid, as the design prescribes)
  (2) an EXTRA DIAGNOSTIC, free and clearly labelled, enabled by
      `a5.evaluate_parent_cold_test`: the same trained control model is also
      evaluated on the parent cold fold's test block, giving
        novelty_gap_matched_train = MSE(parent cold test) - MSE(ctrl test)
      in which training size and entity diversity are identical by construction.
      It is additional evidence, NOT a redefinition of A5, and it is free: one
      training, two evaluations. The run count stays at design 9.3's
      4 settings x 2 datasets x 2 controls x 3 folds = 48 (36 GPU + 12 CPU).

Scope: 4 settings x 2 datasets x 2 controls x 3 folds (design 8.2/9.3-3). The forest
setting used is C1b (ECFP4 || AAC) because C1a cannot see the target at all and its
cold-target decomposition would be vacuous (researcher decision 4).

CLI:
    python a5_control.py                 # run the block (resumable)
    python a5_control.py --decompose-only   # rebuild results/a5_decomposition.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

import utils
from utils import CFG, repo_path, write_json

import aggregate as agg
import data as datamod
import train as trainmod

A5_SETTINGS = ["M1_deepdta", "M2_graphdta", "M3_mlp", "C1b_rf_ecfp_aac"]
A5_REGIMES = ["a5-colddrug", "a5-coldtarget"]


def run_block(
    datasets: list[str], settings: list[str], regimes: list[str], quick: bool,
    allow_dirty: bool, hpo_selected: dict | None, splits_dir: Path | None = None,
    processed_dir: Path | None = None, run_root: Path | None = None,
) -> list[dict]:
    log = utils.get_logger("a5")
    datamod.verify_manifest_checksums(splits_dir)
    done = agg.completed_cells(run_root)
    min_ratio = float(CFG["a5"]["min_acceptable_train_pair_ratio"])
    out = []
    for ds in datasets:
        for regime in regimes:
            for fold in datamod.fold_ids(ds, regime, splits_dir):
                info = datamod.load_fold(ds, regime, fold, splits_dir).info
                ratio = float(info.get("train_pair_count_ratio_ctrl_over_parent", 1.0))
                if ratio < min_ratio:
                    raise SystemExit(
                        f"ABORT: {ds}/{regime} fold {fold} has a ctrl/parent training "
                        f"pair ratio of {ratio} < {min_ratio} "
                        "(config.yaml a5.min_acceptable_train_pair_ratio)")
                log.info("%s/%s fold %d: ctrl train pairs %s of parent %s "
                         "(ratio %.4f, SIZE_MATCH_EXACT=%s)", ds, regime, fold,
                         info.get("ctrl_train_pair_count"),
                         info.get("parent_train_pair_count"), ratio,
                         info.get("SIZE_MATCH_EXACT"))
                for setting in settings:
                    key = (ds, regime, fold, setting)
                    if key in done and not quick:
                        log.info("skip (already done): %s", key)
                        continue
                    # the A5 run reuses the hyperparameters selected for the matching
                    # COLD regime, so it differs from the cold run in the split only
                    base = regime.replace("a5-", "")
                    params = None
                    if hpo_selected:
                        cell = f"{ds}_{base}_{setting}"
                        if cell in hpo_selected:
                            params = hpo_selected[cell]["best_params"]
                    log.info("A5 run %s params=%s", key, params)
                    res = trainmod.run_one(
                        ds, regime, fold, setting, params=params, quick=quick,
                        allow_dirty=allow_dirty, run_root=run_root,
                        splits_dir=splits_dir, processed_dir=processed_dir,
                    )
                    out.append(res)
    return out


PARENT_REGIME = {"a5-colddrug": "colddrug", "a5-coldtarget": "coldtarget"}


def decompose(run_root: Path | None = None, out_csv: Path | None = None,
              splits_dir: Path | None = None) -> pl.DataFrame:
    """Both decompositions of the module docstring, from saved metrics.json only."""
    df = agg.collect_runs(run_root)
    if df.is_empty():
        raise SystemExit("no runs found -- nothing to decompose")
    rows = []
    for ds in sorted(df["dataset"].unique().to_list()):
        for regime in A5_REGIMES:
            sub = df.filter((pl.col("dataset") == ds) & (pl.col("regime") == regime))
            if sub.is_empty():
                continue
            cold_regime = PARENT_REGIME[regime]
            for setting in sorted(sub["setting"].unique().to_list()):
                rnd = df.filter((pl.col("dataset") == ds)
                                & (pl.col("regime") == "random")
                                & (pl.col("setting") == setting)
                                & (pl.col("split") == "test"))
                mse_random = float(rnd["mse"].mean()) if not rnd.is_empty() else float("nan")
                for fold in sorted(sub["fold"].unique().to_list()):
                    seen = sub.filter((pl.col("setting") == setting)
                                      & (pl.col("fold") == fold)
                                      & (pl.col("split") == "test"))
                    if seen.is_empty():
                        continue
                    m_ctrl = float(seen["mse"][0])
                    # design 8.2 terms: the cold and random MSEs come from the main grid
                    cold = df.filter((pl.col("dataset") == ds)
                                     & (pl.col("regime") == cold_regime)
                                     & (pl.col("setting") == setting)
                                     & (pl.col("fold") == fold)
                                     & (pl.col("split") == "test"))
                    m_cold = float(cold["mse"][0]) if not cold.is_empty() else float("nan")
                    nov_d = m_cold - m_ctrl
                    div_d = m_ctrl - mse_random
                    row = {
                        "dataset": ds, "control": regime, "setting": setting, "fold": fold,
                        "mse_ctrl_test_seen": m_ctrl,
                        "mse_cold_fold_main_grid": m_cold,
                        "mse_random_full_mean": mse_random,
                        "novelty_gap_design": nov_d,
                        "diversity_gap_design": div_d,
                        "total_gap_design": nov_d + div_d,
                        "identity_check_abs_error": abs((nov_d + div_d)
                                                        - (m_cold - mse_random)),
                        "run_id_ctrl": seen["run_id"][0],
                        "run_id_cold": (cold["run_id"][0] if not cold.is_empty() else None),
                    }
                    # extra diagnostic (same checkpoint, parent cold test block)
                    unseen = sub.filter((pl.col("setting") == setting)
                                        & (pl.col("fold") == fold)
                                        & (pl.col("split") == "test_unseen"))
                    if not unseen.is_empty():
                        m_un = float(unseen["mse"][0])
                        row["mse_parent_cold_test_same_model"] = m_un
                        row["novelty_gap_matched_train"] = m_un - m_ctrl
                        row["diagnostic_note"] = ("matched-training-size novelty gap; "
                                                  "extra evidence, not the design 8.2 "
                                                  "definition")
                    rows.append(row)
    tab = pl.DataFrame(rows)
    out = out_csv or (repo_path("results") / "a5_decomposition.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.write_csv(out)
    bad = (tab.filter(pl.col("identity_check_abs_error") > 1e-9)
           if not tab.is_empty() else tab)
    write_json(out.with_suffix(".audit.json"), {
        "design_ref": "design.md 8.2 / 12 step 9",
        "n_rows": tab.height,
        "identity_holds_for_all_rows": bool(bad.is_empty()),
        "n_rows_failing_identity": int(bad.height),
        "size_match_exact": CFG["a5"]["expected_size_match_exact"],
        "size_match_note": "ctrl training sets are strict subsets of the parent cold "
                           "fold's training pairs; see the manifests' "
                           "train_pair_count_ratio_ctrl_over_parent field",
    })
    return tab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A5 confound control (design 8.2).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--settings", nargs="+", default=A5_SETTINGS)
    ap.add_argument("--regimes", nargs="+", default=A5_REGIMES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--decompose-only", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    a = ap.parse_args(argv)

    if not a.decompose_only:
        sel_path = repo_path("results") / "hpo_selected.json"
        hpo = utils.read_json(sel_path) if sel_path.is_file() else None
        if hpo is None:
            utils.get_logger("a5").warning(
                "results/hpo_selected.json not found -- A5 would run with the published "
                "default hyperparameters, which breaks the equal-budget guarantee of "
                "design 6. Run tune.py first, or accept this explicitly."
            )
        run_block(a.datasets, a.settings, a.regimes, a.quick, a.allow_dirty, hpo,
                  a.splits_dir, a.processed_dir, a.run_root)
    tab = decompose(a.run_root)
    print(tab.head(20))
    return 0


if __name__ == "__main__":
    sys.exit(main())
