"""Stage 3 -- A5: pooled grouped-bootstrap BCa intervals on T_E, nu and delta
(design 8.2.2, 8.5.5), the design 8.4.2 T_E gate, and a quantification of how unstable
`nu_share` is across the folds of a cell.

The inference level is the one design 8.4.2 (revision 6, G7) pins: POOLED over the three
A5 folds, unit = the control's grouping entity. The per-fold rows of
results/a5_decomposition.csv stay descriptive.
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
a5 = C.pl.read_csv(C.RESULTS / "a5_decomposition.csv")

UNIT_COL = {"C1": "drug_group", "C2": "target_group"}
A5_SETTINGS = ["M1_deepdta", "M2_graphdta", "M3_mlp", "C1b_rf_ecfp_aac"]

# Where each arm's predictions come from (design 8.2.1): the FULL arm is always the
# parent random fold of the main grid; the COLD arm is a dedicated a5 run on Davis and a
# reused main-grid cold run on KIBA.
PARENT_COLD = {"C1": "colddrug", "C2": "coldtarget"}


def arm_dirs(ds, control, setting):
    """fold -> {arm: run_dir}, read from per_fold.csv / the a5 table, never guessed."""
    res = {}
    sub = a5.filter((C.pl.col("dataset") == ds) & (C.pl.col("control") == control)
                    & (C.pl.col("setting") == setting)).sort("fold")
    for r in sub.iter_rows(named=True):
        res[r["fold"]] = {"cold": C.RUNS / r["run_id_cold"],
                          "warm": C.RUNS / r["run_id_warm"],
                          "full": C.RUNS / r["run_id_full"]}
    return res


out = []
t0 = time.time()
for ds in C.DATASETS:
    for control in ("C1", "C2"):
        man = C.a5_manifest(ds, control)
        eval_by_fold = {f["fold"]: f["eval_pairs"] for f in man["folds"]}
        ucol = UNIT_COL[control]
        for st in A5_SETTINGS:
            ad = arm_dirs(ds, control, st)
            ys, fc, fw, ff, uu, perfold_units = [], [], [], [], [], []
            for fold in sorted(ad):
                ev = eval_by_fold[fold]
                frames = {a: C.load_arm_on_E(ad[fold][a], ev) for a in
                          ("cold", "warm", "full")}
                ids = {a: frames[a]["pair_id"].to_list() for a in frames}
                if not (ids["cold"] == ids["warm"] == ids["full"]):
                    raise AssertionError(f"{ds}/{control}/{st}/f{fold}: the three arms "
                                         "do not cover identical pairs")
                if len(ids["cold"]) != len(set(ev)):
                    raise AssertionError(
                        f"{ds}/{control}/{st}/f{fold}: {len(ids['cold'])} pairs "
                        f"recovered of {len(set(ev))} in E(k)")
                ys.append(frames["cold"]["y"].to_numpy())
                fc.append(frames["cold"]["y_pred"].to_numpy())
                fw.append(frames["warm"]["y_pred"].to_numpy())
                ff.append(frames["full"]["y_pred"].to_numpy())
                u = np.asarray(frames["cold"][ucol].to_list()).astype(str)
                uu.append(u)
                perfold_units.append(int(np.unique(u).size))
            y = np.concatenate(ys)
            units = np.concatenate(uu)
            inf = S.a5_fold_inference(y, np.concatenate(fc), np.concatenate(fw),
                                      np.concatenate(ff), units)
            share = S.nu_share_interval(y, np.concatenate(fc), np.concatenate(fw),
                                        np.concatenate(ff), units)
            sub = a5.filter((C.pl.col("dataset") == ds) & (C.pl.col("control") == control)
                            & (C.pl.col("setting") == st)).sort("fold")
            ns = [r for r in sub["nu_share"].to_list()]
            ns_fin = [x for x in ns if x is not None and np.isfinite(x)]
            rec = {
                "dataset": ds, "control": control, "setting": st,
                "unit": ucol, "n_units_pooled": inf["n_units"],
                "n_units_per_fold": perfold_units,
                "units_disjoint": bool(sum(perfold_units) == inf["n_units"]),
                "n_pairs": inf["n_pairs"],
                "identity_residual_point": inf["identity_residual_point"],
                "identity_residual_max_replicate": inf["identity_residual_max_replicate"],
                "t_e_gate_passes": inf["t_e_gate"]["passes"],
                "t_e_gate_reason": inf["t_e_gate"]["reason"],
                "nu_share_per_fold": ns,
                "nu_share_fold_min": (min(ns_fin) if ns_fin else None),
                "nu_share_fold_max": (max(ns_fin) if ns_fin else None),
                "nu_share_fold_spread": (max(ns_fin) - min(ns_fin)) if len(ns_fin) > 1
                                        else None,
                "nu_share_n_reported_folds": len(ns_fin),
                "nu_share_n_above_one": int(sum(1 for x in ns_fin if x > 1.0)),
                "nu_share_pooled_available": share["available"],
                "nu_share_pooled": (share["result"].estimate if share["available"]
                                    else None),
                "nu_share_pooled_ci": ([share["result"].ci_low, share["result"].ci_high]
                                       if share["available"] else None),
                "nu_share_pooled_ci_method": (share["result"].ci_method
                                              if share["available"] else None),
                "nu_share_pooled_n_valid": (share["result"].n_valid_resamples
                                            if share["available"] else None),
                "mse_cold_E_per_fold": sub["mse_cold_E"].to_list(),
                "mse_warm_E_per_fold": sub["mse_warm_E"].to_list(),
                "mse_full_E_per_fold": sub["mse_full_E"].to_list(),
                "const_floor_mse_E_per_fold": sub["const_floor_mse_E"].to_list(),
                "parent_cold_cell_quarantined": bool(
                    sub["parent_cold_cell_quarantined"].to_list()[0]),
                "all_arms_beat_constant_on_E_per_fold":
                    sub["all_arms_beat_constant_on_E"].to_list(),
                "deficit_frac_per_fold": sub["deficit_frac"].to_list(),
                "cold_arm_source": sub["cold_arm_source"].to_list()[0],
            }
            for k in ("T_E", "nu", "delta"):
                r = inf[k]
                rec[k] = {"estimate": r.estimate, "ci_low": r.ci_low,
                          "ci_high": r.ci_high, "ci_method": r.ci_method,
                          "percentile_ci": list(r.percentile_ci),
                          "p_value": r.p_value, "excludes_zero": r.excludes_zero,
                          "accel_method": r.accel_method, "n_units": r.n_units,
                          "n_pairs": r.n_pairs, "notes": r.notes}
            out.append(rec)
            print(f"[{time.time()-t0:7.1f}s] {ds}/{control}/{st}: "
                  f"T_E={rec['T_E']['estimate']:+.6f} "
                  f"[{rec['T_E']['ci_low']:+.6f},{rec['T_E']['ci_high']:+.6f}] "
                  f"nu={rec['nu']['estimate']:+.6f} "
                  f"[{rec['nu']['ci_low']:+.6f},{rec['nu']['ci_high']:+.6f}] "
                  f"delta={rec['delta']['estimate']:+.6f} "
                  f"[{rec['delta']['ci_low']:+.6f},{rec['delta']['ci_high']:+.6f}] "
                  f"units={rec['n_units_pooled']} gate={rec['t_e_gate_passes']}",
                  flush=True)

(CACHE / "a5_pooled.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"wrote {len(out)} A5 rows in {time.time()-t0:.0f}s")
