"""Stage 2 -- grouped-bootstrap BCa 95 % intervals on the ABSOLUTE pooled test MSE of
every setting in every main-grid cell (design 7.1's machinery applied to a one-sample
statistic). Needed for the per-regime MSE figure; reported with n_units per cell.

All five folds of every cell are pooled, including folds flagged as training failures
(design 8.4.1 G5 forbids averaging survivors). Cells quarantined at the cell level are
computed but carry an explicit flag and must not be printed as a model result.
"""
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
pf = C.per_fold()
QI = C.quarantine_index()

SETTINGS = ["M1_deepdta", "M2_graphdta", "M3_mlp", "C1a_rf_ecfp", "C1b_rf_ecfp_aac",
            "C2_ligand_only", "C3_target_only", "Z1_constant", "Z2_nn_copy"]

out = []
t0 = time.time()
for ds in C.DATASETS:
    for rg in C.REGIMES:
        unit = S.unit_for_regime(rg)
        for st in SETTINGS:
            dirs = C.run_dirs(pf, ds, rg, st)
            frames = [S.load_predictions(d, "test") for d in dirs]
            df = C.pl.concat(frames, how="vertical_relaxed").sort("pair_id")
            y = S.assert_float64(df["y"].to_numpy(), "y")
            f = S.assert_float64(df["y_pred"].to_numpy(), "y_pred")
            unit_col = {"pair": "pair_id", "drug": "drug_group",
                        "target": "target_group"}[unit]
            units = np.asarray(df[unit_col].to_list()).astype(str)

            def stat(idx, y=y, f=f):
                d = f[idx] - y[idx]
                return float(np.dot(d, d) / d.size)

            r = S.cluster_bootstrap(stat, units)
            q = QI.get((ds, rg, None, st))
            folds = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                               & (C.pl.col("setting") == st)
                               & C.pl.col("arm").is_null()).sort("fold"))
            out.append({
                "dataset": ds, "regime": rg, "setting": st, "unit": unit,
                "pooled_mse": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                "ci_method": r.ci_method, "percentile_ci": list(r.percentile_ci),
                "n_units": r.n_units, "n_pairs": r.n_pairs,
                "accel_method": r.accel_method, "z0": r.z0, "accel": r.accel,
                "n_resamples": r.n_resamples, "seed": r.seed, "notes": r.notes,
                "fold_mse": folds["mse"].to_list(),
                "fold_mse_mean": float(np.mean(folds["mse"].to_list())),
                "fold_mse_sd": float(np.std(folds["mse"].to_list(), ddof=1)),
                "const_floor_mse_mean": float(np.mean(folds["const_floor_mse"].to_list())),
                "noise_floor_mse_mean": float(np.mean(folds["noise_floor_mse"].to_list())),
                "ci_mean": float(np.mean(folds["ci"].to_list())),
                # design 8.4.1 G5 is three-way: `flagged` is any cell with k >= 1,
                # `majority` alone means "publishes no mean at all"
                "flagged": q is not None,
                "quarantine_status": None if q is None else q["quarantine_status"],
                "majority_quarantined": C.is_majority(QI, ds, rg, st),
                "minority_flagged": C.is_minority(QI, ds, rg, st),
                "n_failed_folds": None if q is None else q["n_failed_folds"],
                "n_folds_present": None if q is None else q["n_folds_present"],
                "flagged_folds": None if q is None else q["flagged_folds"],
                "g5_footnote": C.g5_footnote(QI, ds, rg, st),
                "run_ids": ";".join(p.name for p in dirs)})
            print(f"[{time.time()-t0:7.1f}s] {ds}/{rg}/{st}: mse={r.estimate:.6f} "
                  f"[{r.ci_low:.6f},{r.ci_high:.6f}] {r.ci_method} n_units={r.n_units}"
                  f"{' [' + out[-1]['quarantine_status'] + ']' if q else ''}", flush=True)

(CACHE / "absolute_mse.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s")
