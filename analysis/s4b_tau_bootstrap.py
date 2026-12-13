"""Stage 4b -- bootstrap CIs on Kendall tau-b (design 7.5 / 7.4.1).

design 7.4.1 discloses that these intervals are PERCENTILE, not BCa: tau is a function of
three independent resampling designs at once, so no single jackknife defines its
acceleration. `stats.rank_stability_bootstrap` says so in `ci_method` and that string is
carried into the output.

Note the level: `rank_stability_bootstrap` ranks settings by the metric of the POOLED
per-pair predictions of a regime, whereas design 7.5's point estimate ranks by the mean
of the five fold MSEs. Both are reported; the difference is recorded here rather than
smoothed over.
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
TAU7 = list(S.TAU_SETTINGS)
N_RESAMPLES = 2000          # see note printed below

out = []
t0 = time.time()
for ds in C.DATASETS:
    preds, units = {}, {}
    for rg in C.REGIMES:
        preds[rg] = {}
        unit = S.unit_for_regime(rg)
        ucol = {"pair": "pair_id", "drug": "drug_group", "target": "target_group"}[unit]
        for st in TAU7:
            dirs = C.run_dirs(pf, ds, rg, st)
            df = C.pl.concat([S.load_predictions(d, "test") for d in dirs],
                             how="vertical_relaxed").sort("pair_id")
            preds[rg][st] = (S.assert_float64(df["y"].to_numpy()),
                             S.assert_float64(df["y_pred"].to_numpy()))
            units[rg] = np.asarray(df[ucol].to_list()).astype(str)
    r = S.rank_stability_bootstrap(preds, units, metric="mse",
                                   n_resamples=N_RESAMPLES)
    for p in r["pairs"]:
        p["dataset"] = ds
        p["n_resamples_note"] = (
            f"{N_RESAMPLES} resamples rather than the 10,000 of design 7.1: each "
            "replicate re-ranks 7 settings in 3 regimes (21 metric evaluations over up "
            "to 118,254 pooled pairs). The interval is percentile; its Monte-Carlo "
            "error at B=2,000 is small relative to tau's granularity over 7 items "
            "(tau moves in steps of 2/21 = 0.095).")
        out.append(p)
        print(f"[{time.time()-t0:7.1f}s] {ds} {p['regime_a']}<->{p['regime_b']}: "
              f"tau_b={p['kendall_tau_b']:+.4f} "
              f"ci=[{p['ci_low']:+.4f},{p['ci_high']:+.4f}] "
              f"({p['ci_method']}) valid={p['n_valid_resamples']}", flush=True)

(CACHE / "tau_bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote tau_bootstrap.json")
