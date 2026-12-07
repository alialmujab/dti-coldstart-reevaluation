"""
noise_ceiling.py -- the irreducible label-noise ceiling (design.md 2.5, hand-off 8b).

Why this script exists: design 2.5.3 and 11.0 quote measured values, and system rule 2
requires every number in the manuscript to come from a committed script rather than
from a document. Running this regenerates them into `results/noise_ceiling.json`.

What it computes (definitions implemented in metrics.py, verbatim from design 2.5.2):

  cell          = (drug_group, target_group); all pairs in a cell have byte-identical
                  model inputs, so every setting in design 3 must predict one value
  MSE_floor(S)  = within-cell label variance pooled over S -- a LOWER BOUND on the MSE
                  of any function of (SMILES, sequence)
  CI_ceiling(S) = 1 - 0.5 * (comparable pairs inside a cell) / Z

Outputs, per dataset:
  * the dataset-level table of design 2.5.3 (cells, conflicting cells, max spread,
    pairs in multi-measurement cells, MSE_floor, MSE_floor on the non-censored subset,
    floor as a % of the constant-predictor MSE of design 11.0)
  * MSE_floor and CI_ceiling for every (regime x fold) TEST set, which is what the
    main table and Figure 1 print next to each MSE (design 2.5.4)
  * for the RANDOM folds only, the floor computed BOTH ways -- cell means from the
    test fold itself, and cell means from the whole dataset. design 2.5.2: the
    difference is the duplicate-input leakage term of the random split, and the count
    of straddling pairs is the number design 2.3 item 3 sends to Limitations.

CLI:
    python noise_ceiling.py                 # both datasets, all regimes, all folds
    python noise_ceiling.py --datasets davis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, write_json

import data as datamod
import metrics as M


def dataset_level(bundle) -> dict:
    """The design 2.5.3 table for one dataset."""
    y = bundle.y
    cells = M.cell_keys(bundle.drug_groups, bundle.target_groups)
    uniq, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    # spread within each cell
    order = np.argsort(inv, kind="mergesort")
    inv_s, y_s = inv[order], y[order]
    bounds = np.flatnonzero(np.diff(inv_s)) + 1
    spreads = np.array([float(b.max() - b.min()) for b in np.split(y_s, bounds)])
    multi = counts > 1
    floor = M.mse_floor(y, cells)
    ceil = M.ci_ceiling(y, cells)
    const = float(np.var(y))
    out = {
        "n_pairs": int(y.size),
        "n_cells": int(uniq.size),
        "n_cells_multi_measurement": int(multi.sum()),
        "n_cells_conflicting": int(((spreads > 0) & multi).sum()),
        "max_spread_within_cell": float(spreads.max()),
        "median_spread_conflicting_cells": (
            float(np.median(spreads[(spreads > 0) & multi]))
            if ((spreads > 0) & multi).any() else 0.0),
        # design 2.3 item 3 quotes "KIBA ... median spread 0.151": that is the median
        # over ALL multi-measurement cells (the zero-spread ones included), not over
        # the conflicting subset. Both are reported so neither reading is ambiguous.
        "median_spread_multi_cells": (float(np.median(spreads[multi]))
                                      if multi.any() else 0.0),
        "n_pairs_in_multi_cells": floor["n_pairs_in_multi_cells"],
        "pct_pairs_in_multi_cells": floor["pct_pairs_in_multi_cells"],
        "mse_floor_all_pairs": floor["mse_floor"],
        "mse_floor_multi_cells_only": floor["mse_floor_multi_cells_only"],
        "ci_ceiling_all_pairs": ceil["ci_ceiling"],
        "const_predictor_mse_all_pairs": const,
        "floor_pct_of_const_predictor": round(100.0 * floor["mse_floor"] / const, 4),
    }
    if bundle.cfg["has_censored"]:
        m = ~bundle.is_censored
        gmeans = {c: float(v) for c, v in zip(
            uniq, np.bincount(inv, weights=y, minlength=uniq.size) / counts)}
        # design 2.5.2 (revision 3, item D1/D2): y_bar_c is computed WITHIN the
        # evaluated set S, always and with no exception -- that is what makes
        # MSE_floor(S) a bound. The whole-dataset variant is a different quantity,
        # is always >= the bound, is NOT a bound, and is named separately.
        f_sub = M.mse_floor(y[m], cells[m])                        # the bound
        f_all = M.mse_floor(y[m], cells[m], ref_means=gmeans)      # full-opt reference
        assert f_sub["mse_floor"] <= f_all["mse_floor"] + 1e-12, \
            "MSE_floor must never exceed MSE_floor^(full-opt) (design 2.5.2)"
        out["noncensored"] = {
            "n_pairs": int(m.sum()),
            "mse_floor": f_sub["mse_floor"],                 # 0.07124 -- THE published one
            "mse_floor_full_opt": f_all["mse_floor"],        # 0.08413 -- A6 reference only
            "mse_floor_cellmeans_from_subset": f_sub["mse_floor"],
            "mse_floor_cellmeans_from_whole_dataset": f_all["mse_floor"],
            "const_predictor_mse": float(np.var(y[m])),
            "ci_ceiling": M.ci_ceiling(y[m], cells[m])["ci_ceiling"],
            "published_bound": "mse_floor (means from S, design 2.5.2 rev 3)",
            "note": "`mse_floor` (0.07124) is the ceiling the paper prints for the A6 "
                    "non-censored row: y_bar_c is computed inside the evaluated subset, "
                    "so no function of (SMILES, sequence) can score below it on that "
                    "subset. `mse_floor_full_opt` (0.08413) uses cell means from the "
                    "WHOLE dataset and is the error of a model emitting the "
                    "dataset-optimal constant per cell while graded only on the subset: "
                    "it is a REFERENCE, it is always >= the bound, it is NOT a lower "
                    "bound and it must never be called irreducible (design 2.5.2, "
                    "revision 3 item D2). Revision 2 of this script published the "
                    "full-opt value under the canonical key; that is fixed here.",
        }
    return out


def per_fold(bundle, regimes: list[str], splits_dir: Path | None, log) -> list[dict]:
    y = bundle.y
    cells = M.cell_keys(bundle.drug_groups, bundle.target_groups)
    uniq, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    global_means = {c: float(m) for c, m in zip(
        uniq, np.bincount(inv, weights=y, minlength=uniq.size) / counts)}
    rows = []
    for regime in regimes:
        try:
            ids = datamod.fold_ids(bundle.name, regime, splits_dir)
        except (FileNotFoundError, KeyError) as exc:
            log.warning("skipping %s/%s: %s", bundle.name, regime, exc)
            continue
        for f in ids:
            fold = datamod.load_fold(bundle.name, regime, f, splits_dir)
            te = fold.test
            fl = M.mse_floor(y[te], cells[te])
            ce = M.ci_ceiling(y[te], cells[te])
            row = {
                "dataset": bundle.name, "regime": regime, "fold": f,
                "n_test_pairs": int(te.size),
                "mse_floor": fl["mse_floor"],
                "mse_floor_multi_cells_only": fl["mse_floor_multi_cells_only"],
                "n_pairs_in_multi_cells": fl["n_pairs_in_multi_cells"],
                "ci_ceiling": ce["ci_ceiling"],
                "const_predictor_mse_train_mean": float(
                    np.mean((y[te] - y[fold.train].mean()) ** 2)),
                "const_predictor_mse_best": float(np.var(y[te])),
            }
            if regime == "random":
                # design 2.5.2: a cell CAN straddle a random split, so the floor is
                # reported both ways and the difference is the leakage term
                fl2 = M.mse_floor(y[te], cells[te], ref_means=global_means)
                row["mse_floor_cellmeans_from_whole_dataset"] = fl2["mse_floor"]
                row["duplicate_input_leakage_term"] = (fl2["mse_floor"]
                                                       - fl["mse_floor"])
                # the pair counts behind this term are in `random_split_straddling`
            rows.append(row)
    return rows


def straddling_pairs(bundle, splits_dir: Path | None) -> dict:
    """design 2.3 item 3 / 2.5.2: pairs whose cell is split across the random
    boundary, i.e. byte-identical input appearing in train and in test with
    different labels. Reported in Limitations with these numbers."""
    y = bundle.y
    cells = M.cell_keys(bundle.drug_groups, bundle.target_groups)
    uniq, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    out = {"n_pairs_in_multi_cells": int((counts[inv] > 1).sum()),
           "pct_pairs_in_multi_cells": round(100.0 * float((counts[inv] > 1).mean()), 4),
           "per_fold": []}
    for f in datamod.fold_ids(bundle.name, "random", splits_dir):
        fold = datamod.load_fold(bundle.name, "random", f, splits_dir)
        in_test = np.zeros(y.size, dtype=bool)
        in_test[fold.test] = True
        n_test_in_cell = np.bincount(inv, weights=in_test.astype(np.float64),
                                     minlength=uniq.size)
        straddles = (n_test_in_cell > 0) & (n_test_in_cell < counts)
        affected = straddles[inv] & in_test
        # of those, the ones whose cell actually carries conflicting labels
        order = np.argsort(inv, kind="mergesort")
        inv_s, y_s = inv[order], y[order]
        bnds = np.flatnonzero(np.diff(inv_s)) + 1
        spread = np.array([float(b.max() - b.min()) for b in np.split(y_s, bnds)])
        conflicting = (spread > 0)[inv] & affected
        out["per_fold"].append({
            "fold": f,
            "n_test_pairs": int(in_test.sum()),
            "n_test_pairs_whose_cell_straddles": int(affected.sum()),
            "n_test_pairs_whose_cell_straddles_and_conflicts": int(conflicting.sum()),
            "pct_of_test": round(100.0 * float(affected.sum()) / in_test.sum(), 4),
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Noise ceiling (design 2.5 / 11.0).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--regimes", nargs="+",
                    default=["random", "colddrug", "coldtarget"])
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    log = utils.get_logger("noise_ceiling")
    report = {
        "design_ref": "design.md 2.5 (definition), 2.5.3 (values), 11.0 (reporting), "
                      "12 hand-off 8b",
        "generated": utils.env_report()["timestamp"],
        "git": {"commit": utils.git_commit()},
        "unit": "cell = (drug_group, target_group)",
        "datasets": {}, "per_fold": [], "random_split_straddling": {},
    }
    for ds in a.datasets:
        b = datamod.load_bundle(ds, a.processed_dir)
        dl = dataset_level(b)
        report["datasets"][ds] = dl
        log.info("%s: cells=%d  MSE_floor=%.5f  CI_ceiling=%.5f  floor=%.2f%% of const",
                 ds, dl["n_cells"], dl["mse_floor_all_pairs"],
                 dl["ci_ceiling_all_pairs"], dl["floor_pct_of_const_predictor"])
        if "noncensored" in dl:
            log.info("   non-censored MSE_floor=%.5f (bound)  "
                     "MSE_floor^(full-opt)=%.5f (reference, NOT a bound)",
                     dl["noncensored"]["mse_floor"],
                     dl["noncensored"]["mse_floor_full_opt"])
        report["per_fold"] += per_fold(b, a.regimes, a.splits_dir, log)
        try:
            report["random_split_straddling"][ds] = straddling_pairs(b, a.splits_dir)
        except (FileNotFoundError, KeyError) as exc:
            log.warning("straddling statistics skipped for %s: %s", ds, exc)

    out = a.out or (repo_path("results") / "noise_ceiling.json")
    write_json(out, report)
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
