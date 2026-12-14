"""Stage 1 -- the pre-registered 36 primary tests (design 7.3.1) + pre-registered
secondaries, each via the design 7.1 grouped cluster bootstrap with BCa 95 % intervals.

Writes a JSON cache; stage 5 turns it into results/stats.csv and results/tables.md.
Nothing here re-implements a statistic: every number comes from src/stats.py.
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


def cell_fold_mse(dataset, regime, setting):
    q = (pf.filter((C.pl.col("dataset") == dataset) & (C.pl.col("regime") == regime)
                   & (C.pl.col("setting") == setting) & C.pl.col("arm").is_null())
         .sort("fold"))
    return np.asarray(q["mse"].to_list(), dtype=np.float64)


def is_quarantined(dataset, regime, setting):
    """design 8.4.1 G5: only a MAJORITY-flagged cell is quarantined (no mean at all)."""
    return C.is_majority(QI, dataset, regime, setting)


def quarantine_note(dataset, regime, *settings):
    """The G5 note, which is DIFFERENT for the two non-clean branches.

    A majority-flagged cell publishes no mean, so a test touching it is not a
    performance claim. A minority-flagged cell IS published (all-folds mean + flag
    count), so its tests are live -- but every claim built on them must carry the
    "k of n folds did not beat the training mean on validation" sentence in the same
    paragraph, naming the folds. Both notes are emitted verbatim into stats.csv.
    """
    bits = []
    for s in settings:
        k = (dataset, regime, None, s)
        if k not in QI:
            continue
        c = QI[k]
        if c["quarantine_status"] == "quarantined_majority":
            bits.append(f"{s} is QUARANTINED under design 8.4.1 G5 "
                        f"({c['n_failed_folds']}/{c['n_folds_present']} folds flagged "
                        f"`does_not_beat_constant_predictor_on_val`, folds "
                        f"{c['flagged_folds']}): a MAJORITY, so the cell publishes no "
                        "mean and this row is not a performance claim")
        else:
            bits.append(f"{s} is MINORITY-FLAGGED under design 8.4.1 G5 and IS "
                        f"published as its all-folds mean: {c['n_folds_flagged'] if 'n_folds_flagged' in c else c['n_failed_folds']} "
                        f"of {c['n_folds_present']} folds did not beat the training mean "
                        f"on validation (folds {c['flagged_folds']}). That sentence must "
                        "appear in the same paragraph as any claim built on this row")
    return "; ".join(bits)


# design 10.1 D2 after the 2026-12-14 re-run: `kiba/colddrug M1_deepdta` was re-tuned to
# 12 DISTINCT configurations of 12 (measured in analysis/s8_hpo_configs.py from
# runs/hpo/kiba_colddrug_M1_deepdta/study.db), so it is no longer a D2 cell.
# `kiba/random M1_deepdta` was NOT re-run and remains the only one.
D2_CELLS = {("kiba", "random", "M1_deepdta"): 8}


def d2_note(dataset, regime, *settings):
    for s in settings:
        k = (dataset, regime, s)
        if k in D2_CELLS:
            return (f"design 10.1 D2: {s} in {dataset}/{regime} was tuned over only "
                    f"{D2_CELLS[k]} DISTINCT configurations of B=12 (power-cut resume "
                    "replayed the sampler's early suggestions). A weaker search "
                    "UNDERSTATES DeepDTA, i.e. the bias points toward this paper's own "
                    "hypothesis. This caveat must appear in the same paragraph as any "
                    "claim built on this row, and the row may not be the sole support "
                    "for a cold-start claim")
    return ""


rows = []
meta = []
t0 = time.time()

PAIRS = [(f["setting_a"], f["setting_b"], f["family_letter"], f["question"])
         for f in S.declared_family()]
SECONDARY = [("Z2_nn_copy", m) for m in S.PRIMARY_MODELS]

for ds in C.DATASETS:
    for rg in C.REGIMES:
        fam = S.cell_key(ds, rg)
        todo = [(a, b, True, letter, qn) for a, b, letter, qn in PAIRS]
        # design 7.3.3 pre-registered secondary: model vs Z2_nn_copy (sign flipped so
        # that `A` is the analytic reference -- see per-row note)
        todo += [(a, b, False, "-", "design 8.3 / 7.3.3: analytic nearest-neighbour "
                  "reference") for a, b in SECONDARY]
        for a, b, primary, letter, question in todo:
            da, db = C.run_dirs(pf, ds, rg, a), C.run_dirs(pf, ds, rg, b)
            t = time.time()
            out = S.compare_from_runs(da, db, rg, metrics=("mse",))
            res = out["results"]["mse"]
            pr = out["pairing"]
            # per-pair squared errors for Cliff's delta (design 7.4)
            pp = S.paired_predictions(da, db, S.unit_for_regime(rg))
            se_a = (pp["f_a"] - pp["y"]) ** 2
            se_b = (pp["f_b"] - pp["y"]) ** 2
            cd = S.cliffs_delta(se_a, se_b)
            fa, fb = cell_fold_mse(ds, rg, a), cell_fold_mse(ds, rg, b)
            dcoh = S.cohens_d(fa, fb)
            wil = S.wilcoxon_fold_level(fa, fb)
            notes = "; ".join(x for x in [
                res.notes, quarantine_note(ds, rg, a, b), d2_note(ds, rg, a, b)] if x)
            r = S.bootstrap_rows(
                {"mse": res}, analysis="grouped_bootstrap", design_ref="design.md 7.1",
                is_primary=primary, dataset=ds, regime=rg, setting_a=a, setting_b=b,
                family=fam, run_ids_a=";".join(p.name for p in da),
                run_ids_b=";".join(p.name for p in db))[0]
            r["notes"] = "; ".join(x for x in [r["notes"], quarantine_note(ds, rg, a, b),
                                               d2_note(ds, rg, a, b)] if x)
            rows.append(r)
            rows.append(S.stats_row(
                analysis="effect_size", design_ref="design.md 7.4", dataset=ds,
                regime=rg, setting_a=a, setting_b=b, family=fam, metric="mse",
                effect_size_name="cliffs_delta_on_per_pair_squared_error",
                effect_size=cd["delta"], tier="secondary", consumes_alpha=False,
                is_primary=False, n_pairs=pr["n_pairs"], n_units=pr["n_units"],
                unit=pr["unit"],
                notes=f"magnitude_romano={cd['magnitude_romano']}; "
                      f"n_x_greater={cd['n_x_greater']}; n_x_less={cd['n_x_less']}; "
                      f"definition={cd['definition']}"))
            rows.append(S.stats_row(
                analysis="effect_size", design_ref="design.md 7.4", dataset=ds,
                regime=rg, setting_a=a, setting_b=b, family=fam, metric="mse",
                effect_size_name="cohens_d_pooled_fold_mse",
                effect_size=dcoh["d_pooled"], tier="secondary", consumes_alpha=False,
                is_primary=False, n_pairs=None,
                notes=(f"d_z_paired={dcoh['d_z_paired']:.4f} (supplement only, design "
                       f"7.4 revision 5); pooled_sd={dcoh['pooled_sd']:.6f}; "
                       f"mean_fold_mse_a={dcoh['mean_a']:.6f}; "
                       f"mean_fold_mse_b={dcoh['mean_b']:.6f}")))
            rows.append(S.stats_row(
                analysis="wilcoxon", design_ref="design.md 7.2", dataset=ds, regime=rg,
                setting_a=a, setting_b=b, family=fam, metric="mse",
                estimate=wil["median_difference"], p_value=wil["p_value"],
                p_method=wil["method"], is_primary=False, tier="secondary",
                consumes_alpha=False, n_units=wil["n_folds"],
                notes=wil["floor_note"]))
            meta.append({"dataset": ds, "regime": rg, "setting_a": a, "setting_b": b,
                         "is_primary": primary, "family_letter": letter,
                         "question": question, "n_pairs": pr["n_pairs"],
                         "n_units": pr["n_units"], "unit": pr["unit"],
                         "estimate": res.estimate, "ci_low": res.ci_low,
                         "ci_high": res.ci_high, "ci_method": res.ci_method,
                         "percentile_ci": list(res.percentile_ci),
                         "p_value": res.p_value, "accel_method": res.accel_method,
                         "z0": res.z0, "accel": res.accel,
                         "n_valid_resamples": res.n_valid_resamples,
                         "cliffs_delta": cd["delta"],
                         "cliffs_magnitude": cd["magnitude_romano"],
                         "d_pooled": dcoh["d_pooled"], "d_z": dcoh["d_z_paired"],
                         "mean_fold_mse_a": dcoh["mean_a"],
                         "mean_fold_mse_b": dcoh["mean_b"],
                         "wilcoxon_p": wil["p_value"],
                         "wilcoxon_min_attainable_p": wil["min_attainable_p"],
                         "quarantine_note": quarantine_note(ds, rg, a, b),
                         "majority_quarantined_settings": [
                             s for s in (a, b) if C.is_majority(QI, ds, rg, s)],
                         "minority_flagged_settings": [
                             s for s in (a, b) if C.is_minority(QI, ds, rg, s)],
                         "g5_footnote": "; ".join(
                             x for x in (C.g5_footnote(QI, ds, rg, a),
                                         C.g5_footnote(QI, ds, rg, b)) if x),
                         "d2_note": d2_note(ds, rg, a, b),
                         "notes": notes})
            print(f"[{time.time()-t0:7.1f}s] {ds}/{rg} {a} vs {b} "
                  f"({'PRIMARY' if primary else 'secondary'}) "
                  f"d={res.estimate:+.6f} [{res.ci_low:+.6f},{res.ci_high:+.6f}] "
                  f"p={res.p_value:.5f} n_units={pr['n_units']} ({time.time()-t:.1f}s)",
                  flush=True)

rows = S.apply_multiplicity(rows)
(CACHE / "primary_rows.json").write_text(json.dumps(rows, indent=1, default=str),
                                         encoding="utf-8")
(CACHE / "primary_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"\nwrote {len(rows)} rows, {len(meta)} comparisons in {time.time()-t0:.0f}s")
