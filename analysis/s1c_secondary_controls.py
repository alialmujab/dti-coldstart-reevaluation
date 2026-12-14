"""Stage 1c -- the two PRE-REGISTERED secondary families of design 7.3.3 that the first
analysis never computed:

    M1/M2/M3  vs  C1a_rf_ecfp      (18 comparisons) -- the #39-analogous row
    M1/M2/M3  vs  C3_target_only   (18 comparisons)

Neither consumes alpha (design 7.3.3), and both are reported with BCa intervals and
effect sizes, never with the word "significant".

Why they are run now: design 7.3.2 says `C1a` "is not dropped ... reported as a
SECONDARY comparison, because it is the configuration closest to #39's claim that
RF-ECFP4 beat its own deep model under cold-drug LOO ... Both numbers appear in the main
table." Until the design 8.4.1 G5 fix, `davis/colddrug C1a_rf_ecfp` had no row in the
main table at all, so that clause was unsatisfiable. It is satisfiable now, and the
reinstated number CONTRADICTS the literature claim the paper leans on, which is exactly
the kind of result that must be tested rather than left as a pair of means.

ALL 36 comparisons are computed, in both families and all six cells, so no comparison is
selected after seeing which one is interesting.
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
MODELS = list(S.PRIMARY_MODELS)
CONTROLS = ["C1a_rf_ecfp", "C3_target_only"]


def cell_fold_mse(ds, rg, st):
    q = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                   & (C.pl.col("setting") == st) & C.pl.col("arm").is_null())
         .sort("fold"))
    return np.asarray(q["mse"].to_list(), dtype=np.float64)


out = []
t0 = time.time()
for ds in C.DATASETS:
    for rg in C.REGIMES:
        for b in CONTROLS:
            for a in MODELS:
                da, db = C.run_dirs(pf, ds, rg, a), C.run_dirs(pf, ds, rg, b)
                res = S.compare_from_runs(da, db, rg, metrics=("mse",))
                r = res["results"]["mse"]
                pr = res["pairing"]
                pp = S.paired_predictions(da, db, S.unit_for_regime(rg))
                cd = S.cliffs_delta((pp["f_a"] - pp["y"]) ** 2,
                                    (pp["f_b"] - pp["y"]) ** 2)
                dco = S.cohens_d(cell_fold_mse(ds, rg, a), cell_fold_mse(ds, rg, b))
                out.append({
                    "dataset": ds, "regime": rg, "setting_a": a, "setting_b": b,
                    "family": ("design 7.3.3 secondary: #39-analogous RF-ECFP4"
                               if b == "C1a_rf_ecfp"
                               else "design 7.3.3 secondary: target-only control"),
                    "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                    "ci_method": r.ci_method, "percentile_ci": list(r.percentile_ci),
                    "p_value": r.p_value, "n_units": r.n_units, "n_pairs": r.n_pairs,
                    "unit": pr["unit"], "accel_method": r.accel_method,
                    "cliffs_delta": cd["delta"],
                    "cliffs_magnitude": cd["magnitude_romano"],
                    "d_pooled": dco["d_pooled"],
                    "mean_fold_mse_a": dco["mean_a"], "mean_fold_mse_b": dco["mean_b"],
                    "majority_quarantined_settings": [
                        s for s in (a, b) if C.is_majority(QI, ds, rg, s)],
                    "minority_flagged_settings": [
                        s for s in (a, b) if C.is_minority(QI, ds, rg, s)],
                    "g5_footnote": "; ".join(x for x in (C.g5_footnote(QI, ds, rg, a),
                                                         C.g5_footnote(QI, ds, rg, b))
                                             if x),
                    "run_ids_a": ";".join(p.name for p in da),
                    "run_ids_b": ";".join(p.name for p in db)})
                print(f"[{time.time()-t0:7.1f}s] {ds}/{rg} {a} vs {b}: "
                      f"d={r.estimate:+.6f} [{r.ci_low:+.6f},{r.ci_high:+.6f}] "
                      f"p={r.p_value:.5f} n_units={pr['n_units']}", flush=True)

(CACHE / "secondary_controls.json").write_text(json.dumps(out, indent=1),
                                               encoding="utf-8")
print(f"wrote {len(out)} secondary comparisons in {time.time()-t0:.0f}s")
