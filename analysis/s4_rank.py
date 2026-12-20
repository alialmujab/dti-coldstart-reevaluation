"""Stage 4 -- design 7.2 Friedman + Nemenyi (descriptive ranking aid) and design 7.5
Kendall tau-b rank stability over the pinned 7 trainable settings, including the
design 10.1 D2 exclusion analysis that the disclosure makes binding.

Quarantine handling, stated rather than hidden: `stats.rank_stability` refuses a subset
chosen after the runs, so for every regime pair we record whether the PINNED 7-setting
statistic is computable under design 8.4.1's rule that a majority-quarantined cell
publishes no mean at all. Where it is not, the value computed over the remaining
settings is reported as EXPLORATORY and is labelled as a different statistic.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import stats as sps
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
pf = C.per_fold()
QI = C.quarantine_index()
TAU7 = list(S.TAU_SETTINGS)
# design 10.1 D2 after the re-run: only kiba/random M1_deepdta is still under-searched
# (8 distinct configurations of 12, measured in s8_hpo_configs.py). kiba/colddrug
# M1_deepdta was re-tuned to 12 of 12.
D2 = [("kiba", "random", "M1_deepdta", 8)]


def fold_mse(ds, rg, st):
    q = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                   & (C.pl.col("setting") == st) & C.pl.col("arm").is_null())
         .sort("fold"))
    return np.asarray(q["mse"].to_list(), dtype=np.float64)


def q_state(ds, rg, st):
    """'' | 'minority(k/n)' | 'majority(k/n)' -- design 8.4.1 granularity rule.

    The kind is taken from the aggregator's own `quarantine_status`, not re-derived.
    """
    k = (ds, rg, None, st)
    if k not in QI:
        return ""
    c = QI[k]
    kind = ("majority" if c["quarantine_status"] == "quarantined_majority"
            else "minority")
    return f"{kind}({c['n_failed_folds']}/{c['n_folds_present']})"


out = {"friedman_nemenyi": [], "rank_stability": [], "quarantine_states": {}}

for ds in C.DATASETS:
    for rg in C.REGIMES:
        for st in TAU7:
            s = q_state(ds, rg, st)
            if s:
                out["quarantine_states"][f"{ds}|{rg}|{st}"] = s

# ------------------------------------------------------------------ Friedman + Nemenyi
for ds in C.DATASETS:
    for rg in C.REGIMES:
        for variant, settings, tier in (
                ("pinned_7_settings", TAU7, "secondary"),
                # only a MAJORITY-flagged cell has no publishable mean (design 8.4.1 G5),
                # so the sensitivity variant drops those and keeps the minority-flagged
                # cells, which the main table publishes as all-folds means
                ("excl_majority_quarantined_settings",
                 [s for s in TAU7 if not q_state(ds, rg, s).startswith("majority")],
                 "exploratory"),
                ("excl_D2_M1_deepdta", [s for s in TAU7 if s != "M1_deepdta"],
                 "exploratory"),
                # design 11.5 S3 (revision 8g): M2_graphdta is demoted after its
                # calibration divergence. The COMPUTED values keep their form; this is
                # a SENSITIVITY only, by the same machinery 10.1 D2 already requires.
                ("excl_demoted_M2_graphdta",
                 [s for s in TAU7 if s != "M2_graphdta"], "exploratory")):
            if len(settings) < 2 or (
                    variant == "excl_majority_quarantined_settings"
                    and len(settings) == len(TAU7)):
                continue
            M = np.column_stack([fold_mse(ds, rg, s) for s in settings])
            fn = S.friedman_nemenyi(M, labels=settings, lower_is_better=True)
            fn.update({
                "dataset": ds, "regime": rg, "variant": variant, "tier": tier,
                "settings": settings,
                "quarantined_settings_included": [s for s in settings if q_state(ds, rg, s)],
                "quarantine_states": {s: q_state(ds, rg, s) for s in settings
                                      if q_state(ds, rg, s)},
                "mean_fold_mse": {s: float(fold_mse(ds, rg, s).mean()) for s in settings},
            })
            out["friedman_nemenyi"].append(fn)
            print(f"{ds}/{rg} [{variant}] Friedman chi2={fn['friedman_statistic']:.4f} "
                  f"p={fn['friedman_p']:.6f} CD={fn['critical_difference']:.4f} "
                  f"k={fn['k']} N={fn['n_blocks']}")

# ------------------------------------------------------------------- rank stability 7.5
for ds in C.DATASETS:
    mse_by_regime = {rg: {s: float(fold_mse(ds, rg, s).mean()) for s in TAU7}
                     for rg in C.REGIMES}
    rs = S.rank_stability(mse_by_regime, lower_is_better=True)
    # which regimes carry a setting with NO publishable mean at all (majority quarantine)
    blocked = {rg: [s for s in TAU7 if q_state(ds, rg, s).startswith("majority")]
               for rg in C.REGIMES}
    minority = {rg: [s for s in TAU7 if q_state(ds, rg, s).startswith("minority")]
                for rg in C.REGIMES}
    for p in rs["pairs"]:
        a, b = p["regime_a"], p["regime_b"]
        blk = sorted(set(blocked[a]) | set(blocked[b]))
        mino = sorted(set(minority[a]) | set(minority[b]))
        p.update({
            "dataset": ds, "variant": "pinned_7_settings",
            "pinned_statistic_computable": not blk,
            "blocking_majority_quarantined_cells": blk,
            "minority_quarantined_cells_included_as_all_folds_mean": mino,
            "tier": "secondary" if not blk else "exploratory",
            "note_quarantine": ("" if not blk else
                                "design 8.4.1: " + ", ".join(blk) +
                                " publish NO mean at all in one of the two regimes, so "
                                "the PINNED 7-setting tau is NOT the pre-registered "
                                "statistic here; this value uses their all-folds mean "
                                "as a ranking input only and is EXPLORATORY")})
    out["rank_stability"] += rs["pairs"]
    out[f"ranks_{ds}"] = rs["ranks"]
    out[f"mean_fold_mse_{ds}"] = mse_by_regime

    # design 10.1 D2 consequence 3: what changes if the two under-searched DeepDTA cells
    # are excluded. Removing a cell removes M1 from the ranking of that regime, so the
    # only honest form is tau over the remaining 6 settings.
    for _excl, _vname, _why in (
            ("M1_deepdta", "excl_D2_M1_deepdta_6_settings",
             "design 10.1 D2 consequence 3: M1_deepdta removed from the ranked set "
             "because its kiba/random cell was tuned over 8 distinct configurations of "
             "B=12 (the kiba/colddrug cell was re-tuned on 2026-12-14 and now has 12 of "
             "12)."),
            ("M2_graphdta", "excl_demoted_M2_graphdta_6_settings",
             "design 11.5 S3 (revision 8g): M2_graphdta removed from the ranked set "
             "because it is demoted after a calibration divergence of 6.29x (Davis) and "
             "10.55x (KIBA) the measured run-to-run movement. The COMPUTED tau keeps "
             "its form; this is a sensitivity only.")):
        six = [s for s in TAU7 if s != _excl]
        mse6 = {rg: {s: mse_by_regime[rg][s] for s in six} for rg in C.REGIMES}
        ranks6 = {rg: sps.rankdata([mse6[rg][s] for s in six]) for rg in C.REGIMES}
        for i in range(len(C.REGIMES)):
            for j in range(i + 1, len(C.REGIMES)):
                ra, rb = C.REGIMES[i], C.REGIMES[j]
                kt = sps.kendalltau(ranks6[ra], ranks6[rb], variant="b")
                rev = int(sum(1 for x in range(len(six))
                              for yy in range(x + 1, len(six))
                              if (ranks6[ra][x] - ranks6[ra][yy]) *
                                 (ranks6[rb][x] - ranks6[rb][yy]) < 0))
                out["rank_stability"].append({
                    "dataset": ds, "regime_a": ra, "regime_b": rb,
                    "variant": _vname,
                    "kendall_tau_b": float(kt.statistic), "p_value": float(kt.pvalue),
                    "n_settings": len(six), "n_reversals": rev,
                    "n_comparable_setting_pairs": len(six) * (len(six) - 1) // 2,
                    "is_primary": False, "tier": "exploratory",
                    "note": (_why + " Removing a setting changes the ranked set, so "
                             "this is NOT the pinned design 7.5 statistic and is "
                             "exploratory"),
                    "blocking_majority_quarantined_cells": sorted(
                        set(blocked[ra]) | set(blocked[rb])),
                    "pinned_statistic_computable": False})

for p in out["rank_stability"]:
    print(f"{p['dataset']} {p['regime_a']}<->{p['regime_b']} [{p['variant']}] "
          f"tau_b={p['kendall_tau_b']:+.4f} reversals={p['n_reversals']}/"
          f"{p['n_comparable_setting_pairs']} computable="
          f"{p.get('pinned_statistic_computable')}")

(CACHE / "rank.json").write_text(json.dumps(out, indent=1, default=str),
                                 encoding="utf-8")
print("wrote rank.json")
