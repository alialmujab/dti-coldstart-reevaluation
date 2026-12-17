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


def _params(run_dir):
    p = Path(run_dir) / "config.json"
    if not p.is_file():
        return None
    return dict(json.loads(p.read_text(encoding="utf-8")).get("params") or {})


def computability(ad):
    """Is this (dataset, control, setting) decomposable from the runs ON DISK NOW?

    Two ways it can fail after the 2026-12-14 `kiba/colddrug M1_deepdta` re-run:

      1. `results/a5_decomposition.csv` names a COLD run that is no longer under
         `runs/` (it was moved to `rerun-archive-kiba-colddrug-M1-deepdta/`), so the
         row describes superseded artefacts;
      2. the COLD and WARM arms no longer carry identical hyperparameters, which
         design 8.2.3 requires and `src/a5_control.py` enforces with a hard ABORT --
         `nu` would otherwise silently absorb a hyperparameter difference.

    Neither is repairable by analysis: it needs the three WARM runs retrained with the
    re-tuned configuration. The row is reported as NOT COMPUTABLE rather than computed
    from a mixture of generations.
    """
    problems = []
    for fold, arms in sorted(ad.items()):
        for a, d in arms.items():
            if not (Path(d) / "predictions.parquet").is_file():
                problems.append(
                    f"fold {fold}: the {a.upper()} run named in "
                    f"results/a5_decomposition.csv ({Path(d).name}) is not under runs/ "
                    "any more -- it was superseded and archived")
        pc, pw = _params(arms["cold"]), _params(arms["warm"])
        if pc is not None and pw is not None and pc != pw:
            problems.append(
                f"fold {fold}: COLD params {pc} != WARM params {pw}; design 8.2.3 "
                "requires them identical (src/a5_control.py aborts on this), so nu is "
                "not interpretable for this row")
    return (not problems), problems


out = []
t0 = time.time()
for ds in C.DATASETS:
    for control in ("C1", "C2"):
        man = C.a5_manifest(ds, control)
        eval_by_fold = {f["fold"]: f["eval_pairs"] for f in man["folds"]}
        ucol = UNIT_COL[control]
        for st in A5_SETTINGS:
            ad = arm_dirs(ds, control, st)
            ok, probs = computability(ad)
            if not ok:
                out.append({
                    "dataset": ds, "control": control, "setting": st,
                    "unit": ucol, "computable": False,
                    "not_computable_reasons": probs,
                    "stale_run_ids_in_a5_csv": {
                        f: {a: Path(d).name for a, d in arms.items()}
                        for f, arms in sorted(ad.items())}})
                print(f"!! {ds}/{control}/{st}: NOT COMPUTABLE on the corrected grid")
                for p in probs:
                    print("     -", p)
                continue
            # ---- design 8.4.2 L6 (revision 8b): where condition 2 fails by MAJORITY
            # quarantine, the components T_E, nu and delta are withheld too, not only
            # the share, because nu's numerator contains `mse_cold_E` and G5 withholds
            # that cell's mean from the main table. `src/a5_control.py` adjudicates this
            # and nulls the components in the CSV; the verdict is CONSUMED here, never
            # re-derived, so this stage must not publish a recomputation of a quantity
            # the owner of the rule has withdrawn.
            csv_rows = a5.filter((C.pl.col("dataset") == ds)
                                 & (C.pl.col("control") == control)
                                 & (C.pl.col("setting") == st)).sort("fold")
            withheld_flags = [bool(x) for x in
                              csv_rows["components_withheld"].to_list()]
            if any(withheld_flags):
                reasons = sorted({r for r in
                                  csv_rows["components_withheld_reason"].to_list() if r})
                codes = sorted({c for c in
                                csv_rows["components_withheld_codes"].to_list() if c})
                out.append({
                    "dataset": ds, "control": control, "setting": st,
                    "unit": ucol, "computable": True,
                    "components_withheld": True,
                    "components_withheld_codes": ";".join(codes),
                    "components_withheld_reason": " | ".join(reasons),
                    "n_folds_withheld": sum(withheld_flags),
                    "n_folds": len(withheld_flags),
                    "parent_cold_cell_flag_sentence":
                        csv_rows["parent_cold_cell_flag_sentence"].to_list()[0],
                    "a5_cold_arm_cell_flag_sentence":
                        csv_rows["a5_cold_arm_cell_flag_sentence"].to_list()[0],
                    "nu_share_pooled_artefact": None,
                    "nu_share_pooled_suppressed_reason":
                        csv_rows["nu_share_pooled_suppressed_reason"].to_list()[0],
                })
                print(f"!! {ds}/{control}/{st}: COMPONENTS WITHHELD "
                      f"({';'.join(codes)}) -- {' | '.join(reasons)}")
                continue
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
                "unit": ucol, "computable": True, "n_units_pooled": inf["n_units"],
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
                # audit 6 M1 -- a dead counter. This used to be
                # `sum(1 for x in ns_fin if x > 1.0)` over the REPORTED shares, which
                # design 8.4.2 condition 6 now empties of every delta < 0 row *before*
                # this line runs: the count was 0 by construction and could never be
                # anything else, while Table 7's column claimed to show how often the
                # ratio exceeds 1. The quantity is counted over ALL folds of the cell,
                # from the artefact's own `delta_negative` flag, so suppressed folds
                # are included -- which is the entire point of the column.
                "nu_share_n_delta_negative_all_folds": int(
                    sum(1 for x in sub["delta_negative"].to_list() if x)),
                "nu_share_n_raw_ratio_above_one_all_folds": int(
                    sum(1 for x in sub["nu_over_T_E_raw"].to_list()
                        if x is not None and np.isfinite(x) and x > 1.0)),
                "nu_share_n_above_one_reported_only_DEAD_COUNTER": int(
                    sum(1 for x in ns_fin if x > 1.0)),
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
                # ---- design 8.4.2 as of revision 8: the SIX-condition gate is decided
                # by src/a5_control.py and emitted per fold and pooled. It is read from
                # the artefact here, never re-applied by hand: condition 6 (delta < 0)
                # used to be my own reporting rule and is now the code's behaviour (J3),
                # and condition 2 is now the three-clause form (J2). s6 cross-checks my
                # independent recomputation against these columns and reports any
                # disagreement rather than silently preferring one of them.
                "nu_share_pooled_artefact": sub["nu_share_pooled"].to_list()[0],
                "nu_share_pooled_suppressed_reason":
                    sub["nu_share_pooled_suppressed_reason"].to_list()[0],
                "nu_over_T_E_pooled_raw": sub["nu_over_T_E_pooled_raw"].to_list()[0],
                "pooled_delta_negative": bool(sub["pooled_delta_negative"].to_list()[0]),
                "delta_ci_contains_zero": bool(
                    sub["delta_ci_contains_zero"].to_list()[0]),
                "nu_share_mandatory_note": sub["nu_share_mandatory_note"].to_list()[0],
                "nu_share_suppressed_codes_per_fold":
                    sub["nu_share_suppressed_codes"].to_list(),
                "nu_share_gate_n_conditions":
                    sub["nu_share_gate_n_conditions"].to_list()[0],
                "condition2_passes_per_fold": sub["condition2_passes"].to_list(),
                "parent_cold_cell_status": sub["parent_cold_cell_status"].to_list()[0],
                "parent_cold_cell_flag_sentence":
                    sub["parent_cold_cell_flag_sentence"].to_list()[0],
                "a5_cold_arm_cell_status":
                    sub["a5_cold_arm_cell_status"].to_list()[0],
                "a5_cold_arm_cell_flag_sentence":
                    sub["a5_cold_arm_cell_flag_sentence"].to_list()[0],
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
