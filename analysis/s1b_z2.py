"""Stage 1b -- EXPLORATORY: `Z2_nn_copy` against the controls in davis/coldtarget.

design 7.3.3 pre-registers only `M1/M2/M3 vs Z2_nn_copy`. The claim under test here --
"a one-line nearest-training-neighbour copier beats EVERY trained setting on unseen
Davis targets" -- also needs the controls, so those comparisons are computed and marked
`tier = exploratory`. They consume no alpha and are not part of the 36.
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
pf = C.per_fold()
QI = C.quarantine_index()

CASES = [("davis", "coldtarget", s) for s in
         ("C1a_rf_ecfp", "C1b_rf_ecfp_aac", "C2_ligand_only", "C3_target_only")]

out = []
t0 = time.time()
for ds, rg, st in CASES:
    da = C.run_dirs(pf, ds, rg, "Z2_nn_copy")
    db = C.run_dirs(pf, ds, rg, st)
    r = S.compare_from_runs(da, db, rg, metrics=("mse",))
    res = r["results"]["mse"]
    pp = S.paired_predictions(da, db, S.unit_for_regime(rg))
    cd = S.cliffs_delta((pp["f_a"] - pp["y"]) ** 2, (pp["f_b"] - pp["y"]) ** 2)
    q = QI.get((ds, rg, None, st))
    out.append({"dataset": ds, "regime": rg, "setting_a": "Z2_nn_copy", "setting_b": st,
                "estimate": res.estimate, "ci_low": res.ci_low, "ci_high": res.ci_high,
                "ci_method": res.ci_method, "percentile_ci": list(res.percentile_ci),
                "p_value": res.p_value, "n_units": res.n_units, "n_pairs": res.n_pairs,
                "unit": r["pairing"]["unit"], "accel_method": res.accel_method,
                "cliffs_delta": cd["delta"], "cliffs_magnitude": cd["magnitude_romano"],
                "tier": "exploratory",
                "quarantined_b": None if q is None else
                    f"{q['n_failed_folds']}/{q['n_folds_present']} folds flagged",
                "run_ids_a": ";".join(p.name for p in da),
                "run_ids_b": ";".join(p.name for p in db)})
    print(f"[{time.time()-t0:6.1f}s] {ds}/{rg} Z2 vs {st}: d={res.estimate:+.6f} "
          f"[{res.ci_low:+.6f},{res.ci_high:+.6f}] p={res.p_value:.5f}", flush=True)

(CACHE / "z2_exploratory.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote z2_exploratory.json")
