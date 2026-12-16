"""Stage 6 -- assemble results/stats.csv (via stats.py's own writer) and
results/tables.md from the stage 1-5 caches. No statistic is computed here.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
J = lambda n: json.loads((CACHE / n).read_text(encoding="utf-8"))  # noqa: E731

prim = J("primary_rows.json")
meta = J("primary_meta.json")
absol = J("absolute_mse.json")
a5p = J("a5_pooled.json")
rank = J("rank.json")
cost = J("cost.json")
z2x = J("z2_exploratory.json")
secx = J("secondary_controls.json")
hpocfg = J("hpo_configs.json")
conv = J("convergence.json")

# ----------------------------------------------------------- bootstrap p-value floor
# audit 5 minor 4: a p-value at the attainable floor of a B-resample bootstrap is a
# BOUND, not an estimate, and printing `0.00020` invites a reader to treat it as one.
# B = 10,000 -> floor 2/(B+1) = 1.9998e-4. Holm multiplies by at most m = 6 and BH by
# 36/rank, so the adjusted values inherit the floor; they are printed as bounds too.
P_FLOOR = 2.0 / (10000.0 + 1.0)
AT_FLOOR = []                      # (table row label) -> for the measured count


def at_floor(p) -> bool:
    """True iff an unadjusted bootstrap p-value sits at the attainable floor."""
    try:
        return float(p) <= P_FLOOR * (1 + 1e-9)
    except (TypeError, ValueError):
        return False


def pfmt(value, bound: bool, nd: int = 5) -> str:
    """Print `< x` for a value whose input p-value is floored, else the value.

    Holm and BH are monotone in the unadjusted p-values, so when the unadjusted p is at
    the floor the computed adjusted value is likewise an upper bound on the adjusted
    value a longer bootstrap would give -- `< x` is the honest rendering of all three.
    """
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "n/a"
    return (f"< {v:.{nd}f}" if bound else f"{v:.{nd}f}")
try:
    taub = J("tau_bootstrap.json")
except FileNotFoundError:
    taub = []

a5csv = C.pl.read_csv(C.RESULTS / "a5_decomposition.csv")


GATE_DISAGREEMENTS = []
PARENT_COLD = {"C1": "colddrug", "C2": "coldtarget"}


def a5_gate(r):
    """The design 8.4.2 SIX-condition gate, **read from the artefact**, not re-applied.

    Since design revision 8 (J2, J3) `src/a5_control.py` decides all six conditions and
    emits them per fold (`nu_share_suppressed_reason` / `_codes`) and pooled
    (`nu_share_pooled`, `nu_share_pooled_suppressed_reason`). Condition 6 (`delta < 0`)
    was my own reporting rule for audit M2 and is now the code's behaviour, so applying
    it by hand a second time would be duplicating an adjudication that has exactly one
    owner. This function therefore reports what the artefact says.

    It still cross-checks: my independent recomputation of the pooled ν, δ and T_E (from
    the predictions, in s3) must agree with the sign the code gated on, and the four
    structural conditions I can see from the artefacts must agree with the code's
    verdict. Any disagreement is collected in GATE_DISAGREEMENTS and printed in the
    table rather than resolved silently in favour of either side.
    """
    published = r.get("nu_share_pooled_artefact") is not None
    reason = r.get("nu_share_pooled_suppressed_reason") or ""

    # --- independent checks against my own recomputation (s3, from predictions)
    mine = []
    if not all(bool(x) for x in r["all_arms_beat_constant_on_E_per_fold"]):
        bad = [i for i, x in enumerate(r["all_arms_beat_constant_on_E_per_fold"])
               if not x]
        mine.append(f"condition 1 fails in fold(s) {bad}")
    if MAJ(r["dataset"], f"a5-{r['control']}", r["setting"], "cold"):
        mine.append("condition 2(b): the A5 COLD-arm cell is majority-quarantined")
    if MAJ(r["dataset"], PARENT_COLD[r["control"]], r["setting"]):
        mine.append("condition 2(a): the parent main-grid cold cell is "
                    "majority-quarantined")
    if not r["t_e_gate_passes"]:
        mine.append("condition 3 (T_E's BCa interval does not exclude 0)")
    if not (abs(r["identity_residual_point"]) < 1e-9):
        mine.append("condition 4 (identity residual >= 1e-9)")
    if r["n_units_pooled"] < 30:
        mine.append(f"condition 5 (n_units = {r['n_units_pooled']} < 30)")
    if r["delta"]["estimate"] < 0:
        mine.append(f"condition 6 (delta = {r['delta']['estimate']:+.6f} < 0 in my "
                    "own recomputation)")
    mine_published = not mine
    if mine_published != published:
        GATE_DISAGREEMENTS.append(
            f"{r['dataset']}/{r['control']}/{r['setting']}: artefact publishes="
            f"{published}, my independent check publishes={mine_published} "
            f"({'; '.join(mine) or 'no condition fails'})")
    return published, reason


def share_note(r):
    """design 8.4.2's two MANDATORY notes, taken verbatim from the artefact.

    (i) the companion flag of condition 6 — a published share whose δ interval contains
        0, i.e. whose complement is not measurably positive;
    (ii) condition 2(a)'s requirement that a row whose PARENT cold cell is
        minority-flagged carries the parent's flag sentence, with the folds named, in
        every table cell, caption and sentence that shows its share.
    """
    return (r.get("nu_share_mandatory_note") or "").strip()
nc = json.loads((C.RESULTS / "noise_ceiling.json").read_text(encoding="utf-8"))
r6 = json.loads((C.RESULTS / "r6_calibration.json").read_text(encoding="utf-8"))
dil = json.loads((C.RESULTS / "duplicate_input_leakage.json").read_text(encoding="utf-8"))
ai = json.loads((C.RESULTS / "aggregate_integrity.json").read_text(encoding="utf-8"))
QI = C.quarantine_index()
TAU7 = list(S.TAU_SETTINGS)
F = C.fmt


def MAJ(ds, rg, st, arm=None):
    """design 8.4.1 G5: does this cell publish NO mean at all?"""
    return C.is_majority(QI, ds, rg, st, arm)


def MIN_(ds, rg, st, arm=None):
    """design 8.4.1 G5: is this cell published as an all-folds mean + flag count?"""
    return C.is_minority(QI, ds, rg, st, arm)

SRC = {  # the hidden source comment emitted under every table
    "main": "results/main_table.csv + results/per_fold.csv + runs/*/predictions.parquet "
            "(pooled BCa via src/stats.py); floors from results/noise_ceiling.json",
    "primary": "runs/*/predictions.parquet via src/stats.py compare_from_runs "
               "(design 7.1), Holm/BH via stats.apply_multiplicity",
    "a5": "results/a5_decomposition.csv + runs/*a5*/predictions.parquet via "
          "stats.a5_fold_inference",
    "rank": "results/per_fold.csv via stats.friedman_nemenyi / stats.rank_stability",
    "cost": "runs/*/metrics.json (cost block)",
    "prov": "results/aggregate_integrity.json",
}

# ============================================================== 1. results/stats.csv
rows = list(prim)


def row(**kw):
    return S.stats_row(**kw)


for r in absol:
    if not r["flagged"]:
        q = ""
    elif r["majority_quarantined"]:
        q = (f"QUARANTINED under design 8.4.1 G5 ({r['n_failed_folds']}/"
             f"{r['n_folds_present']} folds flagged, folds {r['flagged_folds']}): a "
             "majority, so this pooled MSE is a diagnostic and the cell publishes no "
             "mean")
    else:
        q = ("PUBLISHED as an all-folds mean under design 8.4.1 G5 -- " +
             r["g5_footnote"])
    rows.append(row(
        analysis="grouped_bootstrap", design_ref="design.md 7.1 (one-sample)",
        dataset=r["dataset"], regime=r["regime"], setting_a=r["setting"],
        metric="mse", estimate=r["pooled_mse"], ci_low=r["ci_low"],
        ci_high=r["ci_high"], ci_method=r["ci_method"], alpha=0.05,
        is_primary=False, tier="secondary", consumes_alpha=False, unit=r["unit"],
        n_units=r["n_units"], n_pairs=r["n_pairs"], n_resamples=r["n_resamples"],
        seed=r["seed"], z0=r["z0"], accel=r["accel"], accel_method=r["accel_method"],
        percentile_ci_low=r["percentile_ci"][0],
        percentile_ci_high=r["percentile_ci"][1],
        run_ids_a=r["run_ids"],
        notes="; ".join(x for x in [
            r["notes"], q,
            f"fold mean +- SD = {F(r['fold_mse_mean'],6)} +- {F(r['fold_mse_sd'],6)}; "
            f"constant-predictor floor {F(r['const_floor_mse_mean'],6)}; noise floor "
            f"{F(r['noise_floor_mse_mean'],6)}"] if x)))

for r in z2x:
    rows.append(row(
        analysis="grouped_bootstrap", design_ref="design.md 8.3 (exploratory)",
        dataset=r["dataset"], regime=r["regime"], setting_a=r["setting_a"],
        setting_b=r["setting_b"], metric="mse", estimate=r["estimate"],
        ci_low=r["ci_low"], ci_high=r["ci_high"], ci_method=r["ci_method"],
        alpha=0.05, p_value=r["p_value"], p_method="bootstrap_two_sided_percentile",
        is_primary=False, tier="exploratory", consumes_alpha=False, unit=r["unit"],
        n_units=r["n_units"], n_pairs=r["n_pairs"], accel_method=r["accel_method"],
        percentile_ci_low=r["percentile_ci"][0],
        percentile_ci_high=r["percentile_ci"][1],
        effect_size_name="cliffs_delta_on_per_pair_squared_error",
        effect_size=r["cliffs_delta"], run_ids_a=r["run_ids_a"],
        run_ids_b=r["run_ids_b"], publishable=False,
        notes="NOT one of the 36 pre-registered tests and not one of design 7.3.3's "
              "pre-registered secondaries: exploratory, no alpha" +
              (f"; comparator {r['quarantined_b']} (quarantined, design 8.4.1)"
               if r["quarantined_b"] else "")))

for r in secx:
    rows.append(row(
        analysis="grouped_bootstrap", design_ref="design.md 7.3.3 (secondary, no alpha)",
        dataset=r["dataset"], regime=r["regime"], setting_a=r["setting_a"],
        setting_b=r["setting_b"], metric="mse", estimate=r["estimate"],
        ci_low=r["ci_low"], ci_high=r["ci_high"], ci_method=r["ci_method"], alpha=0.05,
        p_value=r["p_value"], p_method="bootstrap_two_sided_percentile",
        is_primary=False, tier="secondary", consumes_alpha=False, unit=r["unit"],
        n_units=r["n_units"], n_pairs=r["n_pairs"], accel_method=r["accel_method"],
        percentile_ci_low=r["percentile_ci"][0],
        percentile_ci_high=r["percentile_ci"][1],
        effect_size_name="cliffs_delta_on_per_pair_squared_error",
        effect_size=r["cliffs_delta"], run_ids_a=r["run_ids_a"],
        run_ids_b=r["run_ids_b"],
        publishable=not r["majority_quarantined_settings"],
        notes="; ".join(x for x in [
            r["family"], f"d_pooled={r['d_pooled']:.4f}",
            f"mean_fold_mse_a={r['mean_fold_mse_a']:.6f}",
            f"mean_fold_mse_b={r['mean_fold_mse_b']:.6f}",
            "PRE-REGISTERED SECONDARY: consumes no alpha and may never be called "
            "significant (design 7.3.3)", r["g5_footnote"]] if x)))

for r in a5p:
    if not r.get("computable", True):
        rows.append(row(
            analysis="a5_decomposition", design_ref="design.md 8.2.2 / 8.2.3",
            dataset=r["dataset"], control=r["control"], setting_a=r["setting"],
            metric="mse", is_primary=False, tier="secondary", consumes_alpha=False,
            unit=r["unit"], publishable=False, gate_passes=False,
            gate_reason="NOT COMPUTABLE on the corrected grid",
            notes="NOT COMPUTABLE: " + " | ".join(r["not_computable_reasons"])))
        continue
    for q in ("T_E", "nu", "delta"):
        rows.append(row(
            analysis="a5_decomposition", design_ref="design.md 8.2.2 / 8.5.5",
            dataset=r["dataset"], control=r["control"], setting_a=r["setting"],
            metric="mse", effect_size_name=q, effect_size=r[q]["estimate"],
            estimate=r[q]["estimate"], ci_low=r[q]["ci_low"], ci_high=r[q]["ci_high"],
            ci_method=r[q]["ci_method"], alpha=0.05, p_value=r[q]["p_value"],
            p_method="bootstrap_two_sided_percentile", is_primary=False,
            tier="secondary", consumes_alpha=False, unit=r["unit"],
            n_units=r[q]["n_units"], n_pairs=r[q]["n_pairs"],
            accel_method=r[q]["accel_method"],
            percentile_ci_low=r[q]["percentile_ci"][0],
            percentile_ci_high=r[q]["percentile_ci"][1],
            excludes_zero=r[q]["excludes_zero"],
            gate_passes=r["t_e_gate_passes"], gate_reason=r["t_e_gate_reason"],
            notes=(f"pooled over 3 A5 folds (design 8.4.2 G7); per-fold units="
                   f"{r['n_units_per_fold']}, disjoint={r['units_disjoint']}; "
                   f"identity residual (point)={r['identity_residual_point']:.3e}, "
                   f"max over replicates={r['identity_residual_max_replicate']:.3e}; "
                   f"cold_arm_source={r['cold_arm_source']}" +
                   ("; PARENT COLD CELL QUARANTINED (design 8.4.2 condition 2)"
                    if r["parent_cold_cell_quarantined"] else ""))))
    pub, why = a5_gate(r)
    note = share_note(r)
    rows.append(row(
        analysis="a5_decomposition", design_ref="design.md 8.4.2 / 8.5.5",
        dataset=r["dataset"], control=r["control"], setting_a=r["setting"],
        metric="mse", effect_size_name="nu_share_pooled",
        effect_size=r["nu_share_pooled_artefact"] if pub else None,
        estimate=r["nu_share_pooled_artefact"] if pub else None,
        ci_low=(r["nu_share_pooled_ci"][0] if (pub and r["nu_share_pooled_ci"])
                else None),
        ci_high=(r["nu_share_pooled_ci"][1] if (pub and r["nu_share_pooled_ci"])
                 else None),
        ci_method=r["nu_share_pooled_ci_method"] if pub else None,
        is_primary=False, tier="secondary",
        consumes_alpha=False, unit=r["unit"], n_units=r["n_units_pooled"],
        gate_passes=pub, publishable=pub,
        gate_reason=(("all six design 8.4.2 conditions hold (read from "
                      "results/a5_decomposition.csv)" if pub else
                      "SUPPRESSED by the design 8.4.2 gate: " + why)
                     + (" | MANDATORY NOTE: " + note if note else "")),
        notes=(f"per-fold nu_share = {r['nu_share_per_fold']}; spread="
               f"{F(r['nu_share_fold_spread'],4)}; folds with delta < 0 (condition 6)="
               f"{r['nu_share_n_above_one']}; folds suppressed by the design 8.4.2 gate="
               f"{3 - r['nu_share_n_reported_folds']}; per-fold suppression codes="
               f"{r['nu_share_suppressed_codes_per_fold']}" +
               ("" if pub else f"; the raw pooled ratio before the gate is "
                               f"{F(r['nu_over_T_E_pooled_raw'],4)} and is NOT "
                               f"reportable as a share"))))

for fn in rank["friedman_nemenyi"]:
    rows.append(row(
        analysis="friedman", design_ref="design.md 7.2 / 7.2.2", dataset=fn["dataset"],
        regime=fn["regime"], metric="mse", estimate=fn["friedman_statistic"],
        p_value=fn["friedman_p"], p_method="friedman_chi2", is_primary=False,
        tier=fn["tier"], consumes_alpha=False, n_units=fn["n_blocks"],
        notes=(f"variant={fn['variant']}; k={fn['k']} settings, N={fn['n_blocks']} "
               f"folds; average ranks "
               f"{dict(zip(fn['settings'], [round(x,4) for x in fn['average_ranks']]))}; "
               f"Nemenyi CD={fn['critical_difference']:.4f}; DESCRIPTIVE ranking aid "
               f"(design 7.2)" +
               (f"; INCLUDES quarantined settings {fn['quarantine_states']}"
                if fn["quarantined_settings_included"] else ""))))
    for p in fn["pairwise"]:
        rows.append(row(
            analysis="nemenyi", design_ref="design.md 7.2", dataset=fn["dataset"],
            regime=fn["regime"], setting_a=p["a"], setting_b=p["b"], metric="mse",
            estimate=p["rank_difference"], p_value=p["p_nemenyi"],
            p_method="nemenyi_studentised_range", is_primary=False, tier=fn["tier"],
            consumes_alpha=False, n_units=fn["n_blocks"],
            notes=(f"variant={fn['variant']}; |rank diff|="
                   f"{p['abs_rank_difference']:.4f} vs CD="
                   f"{fn['critical_difference']:.4f}; exceeds_cd={p['exceeds_cd']}")))

tb = {(x["dataset"], x["regime_a"], x["regime_b"]): x for x in taub}
for p in rank["rank_stability"]:
    k = (p["dataset"], p["regime_a"], p["regime_b"])
    b = tb.get(k) if p["variant"] == "pinned_7_settings" else None
    rows.append(row(
        analysis="rank_stability", design_ref="design.md 7.5", dataset=p["dataset"],
        regime=f"{p['regime_a']}<->{p['regime_b']}", metric="mse",
        effect_size_name="kendall_tau_b", effect_size=p["kendall_tau_b"],
        estimate=p["kendall_tau_b"], p_value=p["p_value"], p_method="kendalltau_b",
        ci_low=None if not b else b["ci_low"], ci_high=None if not b else b["ci_high"],
        ci_method=None if not b else b["ci_method"], is_primary=False,
        tier=p.get("tier", "secondary"), consumes_alpha=False,
        n_units=p["n_settings"],
        n_resamples=None if not b else b["n_resamples"],
        n_valid_resamples=None if not b else b["n_valid_resamples"],
        notes="; ".join(x for x in [
            f"variant={p['variant']}", f"reversals={p['n_reversals']}/"
            f"{p['n_comparable_setting_pairs']}",
            f"pinned_statistic_computable={p.get('pinned_statistic_computable')}",
            p.get("note_quarantine", ""), p.get("note", ""),
            "" if not b else b["n_resamples_note"]] if x)))

df = S.write_stats_csv(rows, C.RESULTS / "stats.csv")
print(f"results/stats.csv: {df.height} rows")

# =================================================================== 2. tables.md
L = []
A = L.append


def src(key):
    A(f"<!-- source: {SRC[key]} -->")
    A("")


A("# Tables — cold-start re-evaluation of DTA models on Davis and KIBA")
A("")
A("Generated by `experiment/analysis/s1..s6` from the run artefacts on disk. Every "
  "number is traceable to a file under `experiment/results/` or `experiment/runs/`; "
  "nothing is estimated, and a quantity that is not computable from the artefacts is "
  "written as such. **No literature value appears anywhere in this file** — see "
  "Table 13.")
A("")
A("Conventions. ΔMSE = MSE(A) − MSE(B); MSE is lower-is-better, so **ΔMSE < 0 means A "
  "is better**. All intervals are BCa 95 % grouped (cluster) bootstrap intervals over "
  "10,000 resamples of the regime's grouping unit (design 7.1) unless the column says "
  "otherwise; percentile intervals never licence a claim (design 8.4.2 G6). "
  "`p` is the two-sided bootstrap percentile p-value, whose attainable floor at "
  "B = 10,000 is 2/(B+1) = 0.0002.")
A("")

# ---------------------------------------------------------------- T1 main table
A("## Table 1 — Main results: pooled test MSE per setting, with BCa 95 % CI")
A("")
abs_ix = {(r["dataset"], r["regime"], r["setting"]): r for r in absol}
for ds in C.DATASETS:
    for rg in C.REGIMES:
        A(f"### {ds} / {rg}")
        A("")
        # design 8.4.1 G5: a minority-flagged cell IS published and IS ranked (its mean
        # is a legitimate all-folds mean); only a majority-flagged cell has no mean
        trainable = [s for s in TAU7 if not MAJ(ds, rg, s)]
        vals = sorted((abs_ix[(ds, rg, s)]["fold_mse_mean"], s) for s in trainable)
        best = vals[0][1] if vals else None
        second = vals[1][1] if len(vals) > 1 else None
        A("| setting | fold MSE mean ± SD (5 folds) | per-fold MSE | pooled MSE | "
          "BCa 95 % CI | n_units | CI (concordance) | const-predictor floor | "
          "noise floor | n_folds_flagged | status |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in TAU7 + ["Z1_constant", "Z2_nn_copy"]:
            r = abs_ix[(ds, rg, s)]
            q = QI.get((ds, rg, None, s))
            name = s
            if s == best:
                name = f"**{s}**"
            elif s == second:
                name = f"<u>{s}</u>"
            nflag = "0"
            folds_cell = ", ".join(F(x, 6) for x in r["fold_mse"])
            if MAJ(ds, rg, s):
                status = (f"**QUARANTINED** (design 8.4.1 G5, {q['n_failed_folds']}/"
                          f"{q['n_folds_present']} folds flagged "
                          "`does_not_beat_constant_predictor_on_val`, folds "
                          f"{q['flagged_folds']} — a MAJORITY) — no mean is published")
                mean_cell = pooled = ci = cim = folds_cell = "— (absent)"
                nflag = f"{q['n_failed_folds']}/{q['n_folds_present']}"
            else:
                if q:   # minority-flagged: published, with the mandatory sentence
                    status = (f"**{q['n_failed_folds']} of {q['n_folds_present']} folds "
                              f"did not beat the training mean on validation** (folds "
                              f"{q['flagged_folds']}); design 8.4.1 G5 publishes the "
                              "ALL-FOLDS mean, flagged folds included")
                    nflag = f"**{q['n_failed_folds']}**"
                else:
                    status = ("analytic reference (design 8.3, exempt from 8.4.1)"
                              if s.startswith("Z") else "")
                mean_cell = f"{F(r['fold_mse_mean'],6)} ± {F(r['fold_mse_sd'],6)}"
                pooled = F(r["pooled_mse"], 6)
                ci = f"[{F(r['ci_low'],6)}, {F(r['ci_high'],6)}]"
                cim = F(r["ci_mean"], 4)
            A(f"| {name} | {mean_cell} | {folds_cell} | {pooled} | {ci} | "
              f"{r['n_units']} | {cim} | {F(r['const_floor_mse_mean'],6)} | "
              f"{F(r['noise_floor_mse_mean'],6)} | {nflag} | {status} |")
        A("")
A("**Bold** = best mean MSE among the trainable settings of the cell that publish a "
  "mean; <u>underlined</u> = second best. `Z1_constant` and `Z2_nn_copy` are analytic "
  "references, not ranked settings (design 7.5 / 8.3).")
A("")
A("**Design 8.4.1 G5 is a three-way rule and this table now implements it literally.** "
  "A cell with **no** flagged fold publishes the normal 5-fold mean; a cell with "
  "1…⌊n/2⌋ flagged folds publishes the **all-folds** mean ± SD — flagged folds "
  "included, survivors never averaged alone — together with `n_folds_flagged`, the "
  "per-fold values and the footnote naming the flagged folds; a cell with a **majority** "
  "flagged publishes no mean at all. Two cells are in the middle branch, both in "
  "`davis/colddrug`: `M3_mlp` (folds 0 and 1 flagged) and `C1a_rf_ecfp` (folds 0 and 4). "
  "Earlier aggregations deleted them; that was stricter than the protocol and is "
  "corrected here (audit 5 item C1). For `C1a_rf_ecfp` — a Random Forest — "
  "\"did not beat the training mean on validation\" cannot be an optimisation failure: "
  "it means the setting carried no signal on those folds, which is a finding about the "
  "setting, not a broken run.")
A("")
src("main")

# ------------------------------------------------- T2 the 36 pre-registered tests
A("## Table 2 — The 36 pre-registered primary tests (design 7.3.1), MSE only")
A("")
A("| # | dataset | regime | A | B | ΔMSE | BCa 95 % CI | p | p Holm (within cell, m=6) "
  "| reject Holm | p BH (over 36) | reject BH | Cliff's δ | d_pooled | n_units | flags |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
holm = {(r["dataset"], r["regime"], r["setting_a"], r["setting_b"]): r for r in prim
        if r["analysis"] == "grouped_bootstrap" and r.get("is_primary")}
n = 0
n_reject_holm = n_reject_bh = n_at_floor = 0
for m in meta:
    if not m["is_primary"]:
        continue
    n += 1
    r = holm[(m["dataset"], m["regime"], m["setting_a"], m["setting_b"])]
    flags = []
    if m.get("majority_quarantined_settings"):
        flags.append("NO-PUBLISHED-MEAN (G5 majority)")
    if m.get("minority_flagged_settings"):
        flags.append("G5-MINORITY-FLAGGED")
    if m["d2_note"]:
        flags.append("D2-UNDERSEARCHED-DEEPDTA")
    if r["reject_holm"]:
        n_reject_holm += 1
    if r["reject_bh"]:
        n_reject_bh += 1
    fl = at_floor(m["p_value"])
    n_at_floor += int(fl)
    A(f"| {n} | {m['dataset']} | {m['regime']} | {m['setting_a']} | {m['setting_b']} | "
      f"{m['estimate']:+.6f} | [{m['ci_low']:+.6f}, {m['ci_high']:+.6f}] | "
      f"{pfmt(m['p_value'], fl)} | {pfmt(r['p_adj_holm'], fl)} | {r['reject_holm']} | "
      f"{pfmt(r['p_adj_bh'], fl)} | {r['reject_bh']} | {F(m['cliffs_delta'],4)} "
      f"({m['cliffs_magnitude']}) | {F(m['d_pooled'],3)} | {m['n_units']} | "
      f"{', '.join(flags) if flags else '—'} |")
A("")
A(f"All 36 tests were computed. Holm rejects {n_reject_holm}/36 at α = 0.05 within "
  f"cells; BH rejects {n_reject_bh}/36 across the family. The family and its comparators "
  "were pinned in design revision 5 (F2: `C1` = `C1b_rf_ecfp_aac`; F3: the matched "
  "single-view control = `C2_ligand_only` in all six cells), i.e. **before** any grid "
  "run existed, so no pairing was resolved after seeing these numbers.")
A("")
A(f"**The bootstrap p-floor.** {n_at_floor} of the 36 unadjusted p-values sit at the "
  "attainable floor 2/(B+1) = 0.0002 of a 10,000-resample bootstrap. A value at the "
  "floor is a **bound**, not an estimate, so it is printed as `< 0.00020`; because Holm "
  "and BH are monotone in the unadjusted p-values, the adjusted entries of such a row "
  "are printed as bounds too (`< 0.00120` for a floored row at Holm rank 1 of m = 6, "
  "`< 0.00033` for BH at rank 36 of 36 — the exact bound of each row is in its own "
  "cell). A smaller p cannot be resolved without a larger B; nothing in this paper rests "
  "on the difference between 2e-4 and 0.")
A("")
A("`NO-PUBLISHED-MEAN (G5 majority)` marks a test one of whose sides is a cell with a "
  "**majority** of folds flagged, which design 8.4.1 G5 says publishes no mean at all; "
  "the interval is computed from all five folds (never from survivors) but the row is "
  "not a performance claim. `G5-MINORITY-FLAGGED` marks a test touching a cell with "
  "1…⌊n/2⌋ flagged folds: that cell **is** published as its all-folds mean, so the test "
  "is live, and the sentence \"k of n folds did not beat the training mean on "
  "validation (folds …)\" must appear in the same paragraph as the claim. "
  "`D2-UNDERSEARCHED-DEEPDTA` now marks the **one** remaining cell of design 10.1 D2 — "
  "`kiba/random M1_deepdta`, 8 distinct configurations of B = 12 (Table 14) — after "
  "`kiba/colddrug M1_deepdta` was re-tuned to 12 of 12 on 2026-12-14; the bias "
  "understates DeepDTA, i.e. it points toward this paper's own hypothesis, and the "
  "caveat must appear in the same paragraph as any claim built on that row.")
A("")
src("primary")

# ------------------------------------------------------- T3 secondary + exploratory
A("## Table 3 — `Z2_nn_copy`, the nearest-training-neighbour copier (design 8.3)")
A("")
A("| dataset | regime | A | B | ΔMSE | BCa 95 % CI | p | Cliff's δ | n_units | tier |")
A("|---|---|---|---|---|---|---|---|---|---|")
for m in meta:
    if m["is_primary"] or m["setting_a"] != "Z2_nn_copy":
        continue
    A(f"| {m['dataset']} | {m['regime']} | {m['setting_a']} | {m['setting_b']} | "
      f"{m['estimate']:+.6f} | [{m['ci_low']:+.6f}, {m['ci_high']:+.6f}] | "
      f"{pfmt(m['p_value'], at_floor(m['p_value']))} | {F(m['cliffs_delta'],4)} | "
      f"{m['n_units']} | secondary (pre-registered, design 7.3.3) |")
for r in z2x:
    A(f"| {r['dataset']} | {r['regime']} | {r['setting_a']} | {r['setting_b']} | "
      f"{r['estimate']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | "
      f"{pfmt(r['p_value'], at_floor(r['p_value']))} | {F(r['cliffs_delta'],4)} | "
      f"{r['n_units']} | **exploratory** (not pre-registered) |")
A("")
A("p-values at the 10,000-resample bootstrap floor are printed as `< 0.00020` (a bound, "
  "not an estimate).")
A("")
src("primary")

# ------------------------------- T3b pre-registered secondary controls (C1a and C3)
A("## Table 3b — The two pre-registered **secondary** control families (design 7.3.3): "
  "models vs `C1a_rf_ecfp` and vs `C3_target_only`")
A("")
A("| dataset | regime | A | B | ΔMSE | BCa 95 % CI | p (no α) | Cliff's δ | d_pooled | "
  "mean fold MSE A | mean fold MSE B | n_units | flags |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in secx:
    flags = []
    if r["majority_quarantined_settings"]:
        flags.append("NO-PUBLISHED-MEAN (G5 majority)")
    if r["minority_flagged_settings"]:
        flags.append("G5-MINORITY-FLAGGED")
    if r["dataset"] == "kiba" and r["regime"] == "random" \
            and r["setting_a"] == "M1_deepdta":
        flags.append("D2-UNDERSEARCHED-DEEPDTA")
    # design 8.4.1 G5: a majority-flagged cell publishes NO mean, so its mean column is
    # blank here too -- the paired difference is a diagnostic, the mean would be a result
    maj_a = MAJ(r["dataset"], r["regime"], r["setting_a"])
    maj_b = MAJ(r["dataset"], r["regime"], r["setting_b"])
    A(f"| {r['dataset']} | {r['regime']} | {r['setting_a']} | {r['setting_b']} | "
      f"{r['estimate']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | "
      f"{pfmt(r['p_value'], at_floor(r['p_value']))} | {F(r['cliffs_delta'],4)} "
      f"({r['cliffs_magnitude']}) | {F(r['d_pooled'],3)} | "
      f"{'— (no mean published)' if maj_a else F(r['mean_fold_mse_a'],6)} | "
      f"{'— (no mean published)' if maj_b else F(r['mean_fold_mse_b'],6)} | "
      f"{r['n_units']} | {', '.join(flags) if flags else '—'} |")
A("")
A("**These 36 comparisons consume no α and the word \"significant\" may not be used of "
  "them** (design 7.3.3). They are reported because design 7.3.2 requires it: `C1a` is "
  "run across the grid precisely as the row closest to the literature claim that an "
  "RF on ECFP4 beat the authors' own deep model under a cold-drug split, and that "
  "clause ends \"**both numbers appear in the main table**\". Until the design 8.4.1 G5 "
  "correction, `davis/colddrug C1a_rf_ecfp` had no row at all, so the comparison could "
  "not be made; it can now, and it is computed for **all six cells and both control "
  "families**, so no comparison was selected after its result was seen. The first "
  "analysis omitted both families; that omission is corrected here rather than "
  "explained away.")
A("")
A("The `davis/colddrug` block is the one that bears on the literature claim, and it goes "
  "**against** it: `C1a_rf_ecfp` has the *highest* mean MSE of the six settings that "
  "publish a mean in that cell (0.756565, Table 1), above `M1_deepdta` 0.713514, "
  "`M2_graphdta` 0.749290 and `M3_mlp` 0.753119, and above the `C3_target_only` control "
  "0.736132. The paired intervals in this table say how much of that ordering the data "
  "actually support. **`C1a_rf_ecfp` in `davis/colddrug` is itself minority-flagged: 2 "
  "of 5 folds (folds 0 and 4) did not beat the training mean on validation**, and that "
  "sentence belongs in the same paragraph as any use of these rows — in either "
  "direction. For a Random Forest it cannot indicate failed optimisation; it says the "
  "ECFP4-only configuration carried no signal on those two folds.")
A("")
src("primary")

# ------------------------------------------------------------- T4 Friedman/Nemenyi
A("## Table 4 — Friedman + Nemenyi over the trainable settings (descriptive, design 7.2)")
A("")
A("| dataset | regime | variant | k | N | Friedman χ² | p | Nemenyi CD | "
  "average ranks (1 = best) | quarantined settings included |")
A("|---|---|---|---|---|---|---|---|---|---|")
for fn in rank["friedman_nemenyi"]:
    ranks = ", ".join(f"{s} {v:.2f}" for s, v in
                      sorted(zip(fn["settings"], fn["average_ranks"]),
                             key=lambda t: t[1]))
    A(f"| {fn['dataset']} | {fn['regime']} | {fn['variant']} | {fn['k']} | "
      f"{fn['n_blocks']} | {fn['friedman_statistic']:.4f} | {fn['friedman_p']:.6f} | "
      f"{fn['critical_difference']:.4f} | {ranks} | "
      f"{fn['quarantine_states'] if fn['quarantined_settings_included'] else '—'} |")
A("")
A("Design 7.2 designates Friedman/Nemenyi a **descriptive ranking aid** with five "
  "blocks, not a significance test; it consumes no α. The `pinned_7_settings` variant "
  "uses the per-fold MSE of all five folds of every setting, including settings whose "
  "cell is **majority**-flagged — those enter as a ranking input only and their MSE is "
  "not published as a model result; minority-flagged cells enter as their published "
  "all-folds mean. The `excl_majority_quarantined_settings` variant is the sensitivity "
  "analysis and is exploratory, because dropping a setting after seeing which cells the "
  "gate caught changes the ranked set.")
A("")
src("rank")

# ------------------------------------------------------------- T5 rank stability
A("## Table 5 — RQ5 rank stability: Kendall τ-b between regimes (design 7.5)")
A("")
A("| dataset | regime pair | variant | τ-b | 95 % CI (percentile) | reversals | "
  "pinned statistic computable? | blocking quarantined cells |")
A("|---|---|---|---|---|---|---|---|")
for p in rank["rank_stability"]:
    b = tb.get((p["dataset"], p["regime_a"], p["regime_b"])) \
        if p["variant"] == "pinned_7_settings" else None
    ci = "not computed" if not b else f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
    A(f"| {p['dataset']} | {p['regime_a']} ↔ {p['regime_b']} | {p['variant']} | "
      f"{p['kendall_tau_b']:+.4f} | {ci} | {p['n_reversals']}/"
      f"{p['n_comparable_setting_pairs']} | "
      f"{p.get('pinned_statistic_computable')} | "
      f"{', '.join(p.get('blocking_majority_quarantined_cells') or []) or '—'} |")
A("")
A("τ is computed over the seven trainable settings pinned in design 7.5 "
  f"({', '.join(TAU7)}); `Z1_constant` and `Z2_nn_copy` are excluded by that clause and "
  "drawn as reference lines instead. The τ intervals are **percentile, not BCa** "
  "(design 7.4.1): τ is a function of three independent resampling designs at once, so "
  "no single jackknife defines its acceleration.")
A("")
A("**`pinned_statistic_computable = False` is the important column.** Under design "
  "8.4.1 a majority-quarantined cell publishes no mean at all, and five of the six "
  "pre-registered regime pairs contain such a cell (`C2_ligand_only` in "
  "`davis/colddrug`, `C3_target_only` in `davis/coldtarget` and in `kiba/coldtarget`). "
  "For those five pairs the value printed uses the quarantined cells' all-folds mean as "
  "a ranking input and is therefore **exploratory, not the pre-registered τ**. The one "
  "pair that is computable as pre-registered is `kiba random ↔ colddrug`. "
  "The `excl_D2_M1_deepdta_6_settings` rows are design 10.1 D2 consequence 3 — the "
  "exclusion analysis the disclosure makes binding.")
A("")
src("rank")

# ----------------------------------------- T5b descriptive degradation / retention
A("## Table 5b — Between-regime degradation Δ_MSE and relative retention R_CI "
  "(design 7.4)")
A("")
A("| dataset | setting | MSE random | MSE cold-drug | Δ_MSE cold-drug | MSE cold-target "
  "| Δ_MSE cold-target | CI random | R_CI cold-drug | R_CI cold-target |")
A("|---|---|---|---|---|---|---|---|---|---|")
for ds in C.DATASETS:
    for s in TAU7:
        g = {rg: abs_ix[(ds, rg, s)] for rg in C.REGIMES}
        # only a majority-flagged cell has no publishable mean (design 8.4.1 G5)
        q = {rg: MAJ(ds, rg, s) for rg in C.REGIMES}

        def cell(rg, key, nd=6):
            return "— (absent)" if q[rg] else F(g[rg][key], nd)

        def dlt(rg):
            if q[rg] or q["random"]:
                return "— (absent)"
            return f"{S.absolute_degradation(g[rg]['fold_mse_mean'], g['random']['fold_mse_mean']):+.6f}"

        def rci(rg):
            if q[rg] or q["random"]:
                return "— (absent)"
            r = S.retention_r_ci(g[rg]["ci_mean"], g["random"]["ci_mean"])
            return F(r["r_ci"], 4) if np.isfinite(r["r_ci"]) else f"n/a ({r['reason']})"

        A(f"| {ds} | {s} | {cell('random','fold_mse_mean')} | "
          f"{cell('colddrug','fold_mse_mean')} | {dlt('colddrug')} | "
          f"{cell('coldtarget','fold_mse_mean')} | {dlt('coldtarget')} | "
          f"{cell('random','ci_mean',4)} | {rci('colddrug')} | {rci('coldtarget')} |")
A("")
A("Δ_MSE and R_CI are **descriptive effect sizes** (design 7.4, 7.3.3): no p-value and "
  "no confidence interval is attached to them here, because the two regimes are scored "
  "on *different* test pairs, so design 7.1's paired grouped bootstrap does not apply "
  "and a paired interval would be fabricated. R_CI = (CI_regime − 0.5)/(CI_random − 0.5) "
  "is the fraction of above-chance ranking skill that survives the regime change. Cells "
  "whose setting is **majority**-flagged in either regime are printed as absent rather "
  "than computed; the two minority-flagged `davis/colddrug` cells (`M3_mlp`, "
  "`C1a_rf_ecfp`) are present, as design 8.4.1 G5 requires, and each carries its flag "
  "count in Table 1 and Table 9.")
A("")
src("main")

# ------------------------------------------------------------------ T6 A5 pooled
A("## Table 6 — A5 confound control: pooled decomposition T_E = ν + δ (design 8.2.2)")
A("")
A("| dataset | control | setting | T_E | BCa 95 % CI | ν (novelty) | BCa 95 % CI | "
  "δ (size+diversity) | BCa 95 % CI | ν_share (pooled) | CI | n_units (pooled / "
  "per fold) | T_E gate | identity residual |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in a5p:
    if not r.get("computable", True):
        A(f"| {r['dataset']} | {r['control']} | {r['setting']} | **NOT COMPUTABLE** | — "
          "| — | — | — | — | — | — | — | — | — |")
        continue
    pub, why = a5_gate(r)
    note = share_note(r)
    nsp = (F(r["nu_share_pooled_artefact"], 4) if pub else "**suppressed**")
    if pub and note:
        nsp += " ‡"
    nspci = ("—" if (not pub or not r["nu_share_pooled_available"])
             else f"[{F(r['nu_share_pooled_ci'][0],4)}, "
                  f"{F(r['nu_share_pooled_ci'][1],4)}]")
    A(f"| {r['dataset']} | {r['control']} | {r['setting']} | "
      f"{r['T_E']['estimate']:+.6f} | [{r['T_E']['ci_low']:+.6f}, "
      f"{r['T_E']['ci_high']:+.6f}] | {r['nu']['estimate']:+.6f} | "
      f"[{r['nu']['ci_low']:+.6f}, {r['nu']['ci_high']:+.6f}] | "
      f"{r['delta']['estimate']:+.6f} | [{r['delta']['ci_low']:+.6f}, "
      f"{r['delta']['ci_high']:+.6f}] | {nsp} | {nspci} | "
      f"{r['n_units_pooled']} / {r['n_units_per_fold']} | "
      f"{'pass (all six)' if pub else 'FAIL — ' + why} | "
      f"{r['identity_residual_point']:.1e} (≤ "
      f"{r['identity_residual_max_replicate']:.1e} over replicates) |")
A("")
A("**All 16 rows are computable again.** `kiba / C1 / M1_deepdta` was not computable in "
  "the previous version of this table: its COLD arm had been re-trained at the re-tuned "
  "configuration while the three `kiba/a5-C1` WARM runs still carried the superseded one, "
  "and design 8.2.3 requires the two arms to be hyperparameter-identical. The three WARM "
  "runs were re-trained at `n_filters` 96 / `lr` 2.217e-4 on 2026-12-14, "
  "`src/a5_control.py --decompose` no longer aborts, and the row is restored: ν_share "
  "(pooled) = 0.8801. Its WARM arm spans two commits (`636d024`, `88be1fd`) — the only "
  "cell in the study whose `n_commits` is 2 (Table 12).")
A("")
A("**The gate is the code's, not the analyst's (design revision 8, J2 and J3).** This "
  "column is **read from `results/a5_decomposition.csv`**; nothing in it is re-applied "
  "here. Two conditions changed since the previous version of this table and both are "
  "now adjudicated in exactly one place: **condition 2** is the three-clause form — (a) "
  "the parent main-grid cold cell must not be *majority*-quarantined (a minority-flagged "
  "parent now **satisfies** the clause and the row carries the parent's flag sentence), "
  "(b) the A5 COLD arm's own cell must likewise not be majority-quarantined, (c) no arm "
  "flagged by criterion 2 — and **condition 6** withholds the share wherever δ < 0 at "
  "the point estimate, which was this analyst's reporting remedy for audit M2 and is now "
  "the gate's own behaviour with a machine-readable "
  "`nu_share_suppressed_reason = delta_negative_share_not_defined`. The analyst's "
  "independent recomputation of all six conditions was compared row by row against the "
  "artefact and **agrees on all 16 pooled rows and all 48 per-fold rows**; any "
  "disagreement would have been printed here rather than resolved silently.")
A("")
A("‡ marks a published share carrying design 8.4.2's **mandatory note** — either the "
  "companion flag of condition 6 (δ's BCa interval contains 0, so the share's complement "
  "is not measurably positive) or condition 2(a)'s parent flag sentence. The notes are "
  "reproduced verbatim from the artefact in `results/stats.csv` and in the list below "
  "this table.")
A("")
_notes = [(r, share_note(r)) for r in a5p if share_note(r)]
if _notes:
    A("**Mandatory notes attached to individual rows (verbatim from "
      "`results/a5_decomposition.csv`):**")
    A("")
    for r, nt in _notes:
        pub, _ = a5_gate(r)
        A(f"- `{r['dataset']}/{r['control']}/{r['setting']}` "
          f"({'share published' if pub else 'share suppressed'}): {nt}")
    A("")
if GATE_DISAGREEMENTS:
    A("**DISAGREEMENT between the artefact's gate and the analyst's independent "
      "recomputation — unresolved and printed rather than silently settled:**")
    A("")
    for d in GATE_DISAGREEMENTS:
        A(f"- {d}")
    A("")
else:
    A("No disagreement was found between the gate recorded in the artefact and the "
      "analyst's independent recomputation of all six conditions.")
    A("")
A("All three arms are scored on the same evaluation pairs `E(k)`, so ν + δ = T_E is "
  "exact by construction; the residual column is the measured confirmation. The point "
  "residual is exactly 0 on every computable row, and the maximum over all 10,000 "
  "bootstrap replicates is **≤ 1.1e-16** — not exactly 0 (audit 5 minor 1): the "
  "non-zero rounding residual is positive evidence that three different statistics are "
  "evaluated on each resample, and 1.1e-16 is nine orders below the 1e-9 contract. The "
  "inference "
  "level is pooled over the three A5 folds, with the resampling unit the control's "
  "grouping entity and the per-fold unit counts verified disjoint (design 8.4.2 G7). "
  "Davis C1 sits at n_units = 42, inside the marginal 30–50 band that design 8.4.2 G6 "
  "flags: its language must stay exploratory and its percentile interval is printed "
  "beside the BCa one in `results/stats.csv`.")
A("")
src("a5")

# -------------------------------------------------- T7 nu_share instability
A("## Table 7 — How unstable is `ν_share`? Per-cell spread across the three A5 folds")
A("")
A("| dataset | control | setting | ν_share fold 0 | fold 1 | fold 2 | spread | "
  "folds > 1.0 (δ < 0) | folds suppressed by the 8.4.2 gate | pooled ν_share |")
A("|---|---|---|---|---|---|---|---|---|---|")
tot_above, tot_rep, tot_sup = 0, 0, 0
for r in a5p:
    if not r.get("computable", True):
        A(f"| {r['dataset']} | {r['control']} | {r['setting']} | **NOT COMPUTABLE** | — "
          "| — | — | — | — | — |")
        continue
    v = r["nu_share_per_fold"]
    cells = [("suppressed" if x is None else f"{x:.4f}") for x in v]
    tot_above += r["nu_share_n_above_one"]
    tot_rep += r["nu_share_n_reported_folds"]
    tot_sup += 3 - r["nu_share_n_reported_folds"]
    pub, _ = a5_gate(r)
    A(f"| {r['dataset']} | {r['control']} | {r['setting']} | {cells[0]} | {cells[1]} | "
      f"{cells[2]} | {F(r['nu_share_fold_spread'],4)} | "
      f"{r['nu_share_n_above_one']} | {3 - r['nu_share_n_reported_folds']} | "
      f"{F(r['nu_share_pooled_artefact'],4) if pub else '**suppressed**'} |")
A("")
A(f"Across the 48 `(dataset, control, fold, setting)` rows of "
  f"`results/a5_decomposition.csv`, **{tot_rep} report a `ν_share` and {tot_sup} are "
  "suppressed** by the design 8.4.2 six-condition gate. The count fell from 44 reported "
  "in the previous version of this table to "
  f"{tot_rep}, and the difference is **exactly the {tot_above} folds whose δ is "
  "negative** — the rows that used to print a ratio above 1.0. They are now suppressed "
  "by condition 6 in the code (`delta_negative_share_not_defined`) rather than by a "
  "reporting convention in this file. On those folds the WARM arm scored *worse* than "
  "the FULL arm on `E(k)`, so ν exceeds T_E and the complement of the ratio is negative: "
  "it is not a share of anything. The remaining per-fold suppressions are condition 1 "
  "and condition 2(b).")
A("")
A("**The per-fold spread is still the reason not to publish a per-cell share.** The "
  "extreme case is `davis/C1/M2_graphdta`, whose three folds give 0.5083, 0.0012 and "
  "0.0307: a range of 0.507 on a quantity the design wants to read as a fraction. The "
  "pooled value in the last column is a ratio of pooled differences, **not** a summary "
  "of the three fold values, and ν and δ in absolute units (Table 6) remain the "
  "reportable form. Design 8.2.2 already restricts any \"ν explains X % of the "
  "collapse\" claim to T_E with the reconciliation row visible; these numbers show that "
  "even that restricted claim cannot be made per fold.")
A("")
src("a5")

# --------------------------------------------------------- T8 A5 reconciliation
A("## Table 8 — A5 reconciliation: `E(k)` against the full cold test fold (design 8.2.2)")
A("")
A("| dataset | control | setting | fold | MSE_cold on E(k) | MSE_cold on full cold test "
  "fold | |E(k)| | E(k) as fraction of the cold test block | training-pair deficit | "
  "cold-arm source |")
A("|---|---|---|---|---|---|---|---|---|---|")
for r in a5csv.sort(["dataset", "control", "setting", "fold"]).iter_rows(named=True):
    A(f"| {r['dataset']} | {r['control']} | {r['setting']} | {r['fold']} | "
      f"{F(r['mse_cold_E'],6)} | {F(r['mse_cold_full_test'],6)} | {r['n_eval']} | "
      f"{F(r['eval_frac_of_cold_test'],4)} | {F(r['deficit_frac'],6)} | "
      f"{r['cold_arm_source']} |")
A("")
A("`T_E` is **not** the main table's between-regime gap: `E(k)` is the ≈ 20 % of the "
  "cold test block that also fell in the random fold's test block. This table is the "
  "reconciliation row design 8.2.2 requires beside any novelty-share statement.")
A("")
src("a5")

# ------------------------------------------------------------------- T9 quarantine
A("## Table 9 — Cells with at least one flagged fold (design 8.4.1 G5), and what each "
  "publishes")
A("")
A("| dataset | regime | arm | setting | folds flagged | folds present | flagged folds | "
  "design 8.4.1 G5 branch | what the main table publishes | reason | run ids |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
for c in sorted(ai["quarantined_cells"], key=lambda x: (x["dataset"], x["regime"],
                                                        x["setting"])):
    maj = c.get("quarantine_status") == "quarantined_majority"
    ff = QI.get((c["dataset"], c["regime"], c["arm"], c["setting"]), {}) \
        .get("flagged_folds", "")
    branch = ("majority flagged (k > ⌊n/2⌋)" if maj
              else "minority flagged (1 ≤ k ≤ ⌊n/2⌋)")
    pubs = ("**no mean at all** — the cell is absent from `main_table.csv`" if maj else
            "the **all-folds** mean ± SD (flagged folds included), `n_folds_flagged`, "
            "the per-fold values and the footnote naming the flagged folds")
    A(f"| {c['dataset']} | {c['regime']} | {c['arm'] or '—'} | {c['setting']} | "
      f"{c['n_failed_folds']} | {c['n_folds_present']} | {ff or '—'} | {branch} | "
      f"{pubs} | `does_not_beat_constant_predictor_on_val` | "
      f"`{c['run_ids'].split(';')[0]}` … ({len(c['run_ids'].split(';'))} runs) |")
A("")
A(f"`results/training_failures.csv` holds {ai['n_training_failure_rows']} rows — every "
  f"fold of these {ai['n_quarantined_cells']} cells — of which "
  f"**{sum(c['n_failed_folds'] for c in ai['quarantined_cells'])} carry "
  "`training_failure = true`**, all with the single reason "
  f"`does_not_beat_constant_predictor_on_val`. "
  f"{ai['n_minority_flagged_cells']} cells are minority-flagged and are published; "
  f"{ai['n_majority_quarantined_cells']} are majority-flagged and publish no mean.")
A("")
A("**What the epoch-floor evidence does and does not say (corrected — audit 5 item C2, "
  "last paragraph).** The earlier wording — \"not one fold is flagged "
  "`best_epoch_is_first_while_training_loss_still_falling`, so the design 6.5 epoch "
  "floor is not manufacturing collapse out of unconverged optimisation\" — is true about "
  "the **flag** and over-states what the flag covers: design 8.4.1 criterion 2 fires "
  "only at `best_epoch == 1`, so it cannot see a checkpoint taken at epoch 2, 3 or 5. "
  "Measured over the "
  f"{conv['census']['n_trained_runs']} trained runs of the corrected grid (Table 15): "
  f"{conv['census']['n_flagged_best_epoch_is_first']} runs trigger the literal "
  f"criterion; **{conv['census']['n_stopped_exactly_at_30_epoch_floor']} runs stopped "
  f"exactly at the 30-epoch floor**; "
  f"{conv['census']['n_best_epoch_le_5_any']} runs selected a checkpoint within the "
  f"first five epochs, {conv['census']['n_best_epoch_le_5_with_training_loss_still_falling']}"
  " of them with the training loss still falling (each named in Table 15); and "
  f"{conv['census']['n_train_mse_still_falling_at_stop']} of "
  f"{conv['census']['n_trained_runs']} runs stopped with "
  "`train_mse_still_falling = true`. The honest reading: **no fold triggered the "
  "pre-registered degenerate-selection criterion**, which rules out the single pathology "
  "that criterion was written for and nothing wider. It does not establish that early "
  "stopping is innocent of the cold-start gap — that the training loss was still falling "
  "in most runs is the expected signature of validation-based early stopping, but it is "
  "also what an under-trained run looks like, and the two cannot be separated by these "
  "counts alone.")
A("")
src("prov")

# ----------------------------------------------------------------------- T10 cost
A("## Table 10 — Cost: parameters, training time, inference time")
A("")
A("| dataset | setting | device | parameters (min–max over tuned cells) | "
  "train seconds / run (mean ± SD) | epochs run (mean) | total train seconds (15 runs) "
  "| inference seconds per 2,048 pairs (mean ± SD) | peak allocated GB |")
A("|---|---|---|---|---|---|---|---|---|")
for r in cost["per_cell"]:
    pmin, pmax = r["n_parameters_min"], r["n_parameters_max"]
    pstr = "n/a (not a parameterised model)" if pmin is None else (
        f"{pmin:,}" if pmin == pmax else f"{pmin:,}–{pmax:,}")
    A(f"| {r['dataset']} | {r['setting']} | {r['device']} | {pstr} | "
      f"{F(r['train_seconds_mean'],2)} ± {F(r['train_seconds_sd'],2)} | "
      f"{F(r['epochs_run_mean'],1)} | {F(r['train_seconds_total'],1)} | "
      f"{F(r['inference_seconds_per_2048_pairs_mean'],4)} ± "
      f"{F(r['inference_seconds_per_2048_pairs_sd'],4)} | "
      f"{F(r['max_allocated_gb_max'],3)} |")
A("")
A("Parameter counts vary within a dataset because capacity is a tuned hyperparameter "
  "(design 6), so the range over the three regimes is printed rather than a single "
  "number. Inference timing exists only for the GPU settings: `metrics.json` writes "
  "`inference_seconds_per_2048_pairs` for the neural settings, and the RF and the two "
  "analytic references do not record it — those cells are **not computable** from the "
  "artefacts and are left as `n/a` rather than filled in. Times are wall-clock on one "
  "RTX 4070 with other blocks running concurrently (`parallel_workers` in each "
  "`config.json`), so they bound rather than isolate the per-model cost.")
A("")
src("cost")

# ------------------------------------------------------------ T11 floors/ceilings
A("## Table 11 — Measured floors and ceilings per cell (design 2.5, 11.0)")
A("")
A("| dataset | regime | fold | n test pairs | constant-predictor MSE | "
  "irreducible noise floor `MSE_floor` | floor restricted to multi-measurement cells | "
  "CI ceiling | duplicate-input leakage term (random split) |")
A("|---|---|---|---|---|---|---|---|---|")
for r in nc["per_fold"]:
    A(f"| {r['dataset']} | {r['regime']} | {r['fold']} | {r['n_test_pairs']} | "
      f"{F(r['const_predictor_mse_train_mean'],6)} | {F(r['mse_floor'],6)} | "
      f"{F(r['mse_floor_multi_cells_only'],6)} | {F(r['ci_ceiling'],6)} | "
      f"{F(r.get('duplicate_input_leakage_term'),6)} |")
A("")
A("Every MSE in the paper is printed next to the constant-predictor MSE of the same "
  "evaluation set (design 11.0 rule 1) — Table 1 does this per cell. The duplicate-input "
  "leakage term exists only for the random regime, where a cell's two measurements can "
  "fall on opposite sides of the split (design 2.3 item 3): on Davis that affects "
  f"{dil['per_dataset']['davis']['random_split_straddling_per_fold'][0]['pct_of_test']:.2f}"
  "–"
  f"{max(x['pct_of_test'] for x in dil['per_dataset']['davis']['random_split_straddling_per_fold']):.2f}"
  " % of test pairs per fold and on KIBA "
  f"{min(x['pct_of_test'] for x in dil['per_dataset']['kiba']['random_split_straddling_per_fold']):.2f}"
  "–"
  f"{max(x['pct_of_test'] for x in dil['per_dataset']['kiba']['random_split_straddling_per_fold']):.2f}"
  " %.")
A("")
A("<!-- source: results/noise_ceiling.json, results/duplicate_input_leakage.json -->")
A("")

# ----------------------------------------------------------------- T12 provenance
A("## Table 12 — Provenance")
A("")
A("| item | value |")
A("|---|---|")
A(f"| runs aggregated | {ai['n_rows']} |")
A(f"| commits spanned (`n_commits`) | {ai['n_commits']}: "
  + ", ".join(f"`{c[:7]}`" for c in ai["commits"]) +
  " — the grid spans several commits because three blocks were re-run after the "
  "original sweep: the `aggregate.quarantine` G5 fix, the `kiba/colddrug M1_deepdta` "
  "re-tune (2026-12-14), the matching `kiba/a5-C1` WARM re-training, and the "
  "design 10.2 R6 re-run (2026-12-15) |")
_pf = C.per_fold()
_cc = (_pf.group_by("git_commit").len().sort("len", descending=True))
A("| runs per commit | " + "; ".join(
    f"`{r['git_commit'][:7]}` {r['len']}" for r in _cc.iter_rows(named=True)) + " |")
_mixedrows = [r for r in C.main_table().iter_rows(named=True)
              if (r.get("n_commits") or 1) > 1]
A("| cells whose folds span more than one commit (`n_commits > 1`) | "
  + ("**none**" if not _mixedrows else "; ".join(
      f"{r['dataset']}/{r['regime']}"
      f"{'/' + r['arm'] if r['arm'] else ''}/{r['setting']} "
      f"(n_commits = {r['n_commits']})" for r in _mixedrows))
  + " — **this changed**: the previous version of this table said every row carried "
    "`n_commits = 1`, which is no longer true |")
for _tag in ("4ce70b5", "5a7c715", "636d024", "88be1fd"):
    _cells = sorted({f"{r['dataset']}/{r['regime']}"
                     f"{'/' + r['arm'] if r['arm'] else ''}/{r['setting']}"
                     for r in _pf.filter(
                         C.pl.col("git_commit").str.starts_with(_tag)
                     ).iter_rows(named=True)})
    if _cells:
        A(f"| cells on commit `{_tag}` | " + "; ".join(_cells) + " |")
A(f"| dirty working trees | {ai['n_dirty_rows']} |")
A(f"| duplicate (cell, fold) runs | {ai['duplicates']['n_duplicate_cells']} |")
A(f"| distinct split manifests (SHA-256) | {len(ai['provenance']['manifest_sha256'])} |")
A(f"| parameter sources | {', '.join(ai['provenance']['params_sources'])} |")
A("| runs with `params_source = hpo_failed_trials` | 8 — all `kiba/coldtarget/"
  "M2_graphdta` (5 main-grid folds) and its 3 `kiba/a5-C2` WARM runs. That study holds "
  "6 COMPLETE + 6 PRUNED + 1 FAIL = 12 terminal trials, so design 6's "
  "`budget_equal = (complete + pruned) == B` holds; the FAIL is the power-cut orphan of "
  "design 10.1 D1, whose parameter vector reappears among the terminal trials |")
A(f"| integrity problems reported by the aggregator | "
  f"{len(ai['problems'])} |")
A(f"| incomplete cells | {len(ai['incomplete_cells'])} |")
A("")
src("prov")

# --------------------------------------------------------------------- T13 R6
A("## Table 13 — R6 calibration on the publishers' own 6-fold split files "
  "(design 10.2, revision 8/8a)")
A("")
A("### Table 13a — **Published** R6 figures: the fixed-budget runs")
A("")
A("| dataset | setting | MSE | const-predictor floor on that split | CI | r_m² | "
  "Pearson | Spearman | Kendall τ-b | best epoch / epochs run | budget mode | "
  "early stopping | training loss still falling | params_source | literature value | "
  "run id |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
_r6conv = {r["run_id"]: r for r in conv["per_run"]}
_r6pf = {r["run_id"]: r for r in C.per_fold().iter_rows(named=True)}


def _r6_row(r, published=True):
    cv = _r6conv.get(r["run_id"], {})
    pfr = _r6pf.get(r["run_id"], {})
    be = (f"{cv.get('best_epoch')} / {cv.get('epochs_run')}"
          if cv else "n/a (not a trained run)")
    mode = r.get("training_budget_mode", "n/a")
    es = ("disabled" if r.get("early_stopping_disabled")
          else f"patience {r.get('patience', 'n/a')} after the § 6.5 floor")
    lit = ("**[PLACEHOLDER — to be filled by `citation-verifier` from the original "
           "paper's own table]**" if published else "— (not a published figure)")
    A(f"| {r['dataset']} | {r['setting']} | {F(r['mse'],6)} | "
      f"{F(pfr.get('const_floor_mse'),6)} | {F(r['ci'],6)} | "
      f"{F(r['rm2'],4)} | {F(r['pearson'],4)} | {F(r['spearman'],4)} | "
      f"{F(r['kendall_tau_b'],4)} | {be} | {mode} | {es} | "
      f"{cv.get('train_mse_still_falling')} | {pfr.get('params_source', 'default')} | "
      f"{lit} | `{r['run_id']}` |")


for r in r6["runs"]:
    _r6_row(r, published=True)
A("")
A("### Table 13b — **Superseded** patience-stopped runs of 2026-12-13 — provenance only")
A("")
A("| dataset | setting | MSE | const-predictor floor on that split | CI | r_m² | "
  "Pearson | Spearman | Kendall τ-b | best epoch / epochs run | budget mode | "
  "early stopping | training loss still falling | params_source | literature value | "
  "run id |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in r6.get("superseded_runs_patience_stopped", []):
    _r6_row(r, published=False)
A("")
A("> **Caption (design 10.2 item 9 — verbatim, and it may not be paraphrased into "
  "something weaker):** *\"Published R6 figures are the fixed-budget runs (150 epochs, "
  "early stopping disabled, publishers' split files and untuned hyperparameter centres). "
  "The superseded patience-stopped runs of 2026-12-13 are shown for provenance only. The "
  "two sets are **not** a controlled comparison of stopping rules: they differ in the "
  "stopping rule and in the trajectory realisation (`cudnn.benchmark = True`; the two "
  "invocations of `davis/M1_deepdta` diverge from epoch 1, training MSE 2.6747 vs "
  "1.9835), and each condition has n = 1. No difference between a superseded and a "
  "published figure may be attributed to the stopping rule.\"*")
A("")
A("**What this table licenses, and what it does not (design 10.2 item 6.3).** The R6 "
  "block supports a statement about the **regime** — \"our re-implementations land where "
  "the published models land\" — and **no statement about a ranking, a margin, or a "
  "third decimal**. The movement between the two invocations of `davis/M1_deepdta` "
  "(0.0132 test MSE — a confounded sum of the budget change and the trajectory "
  "realisation, see below) is of the same order as the distances a reader would be "
  "tempted to interpret between our figures and the published ones.")
A("")
A("**Each calibration figure is a single run on one published fold at the published "
  "hyperparameter centre; it bounds the regime, it does not estimate it** (design 10.2 "
  "item 7, the mandatory sentence that applies because the 20-run fold rotation was "
  "declined). There is therefore no SD and no confidence interval in this table, and "
  "none may be computed from it: nothing here is a repeated measurement.")
A("")
A("**Run-to-run variation in this study is UNKNOWN** (design 9.6 as amended, revision "
  "8a K4). `cudnn.benchmark = True` is kept for speed, so neural runs are not bit-wise "
  "reproducible; the clause's former second half — \"reproducible to within fold-level "
  "noise\" — was an assertion and has been **withdrawn as never measured**, because **no "
  "two runs in this study share a configuration**: the two R6 invocations of a cell "
  "differ in stopping rule, and the superseded `kiba/colddrug M1_deepdta` runs differ in "
  "hyperparameters. The one clean measured instance of non-determinism is the **epoch-1 "
  "divergence** on `davis/M1_deepdta` (`train_mse_first` 2.674657 vs 1.983500, ≈ 35 % "
  "relative), which no stopping rule can produce because no stopping rule reaches "
  "backwards into epoch 1. The 0.242675 vs 0.255850 test-MSE pair is **not** such an "
  "instance — it confounds non-determinism with the budget change — and is not cited as "
  "evidence of either.")
A("")
A("**These runs are the only figures in this study that are legitimately "
  "comparable to published Davis/KIBA numbers**, because they use the publishers' own "
  "split files (design 11.3 item 3). No literature value is printed here on purpose: "
  "design 11.3 item 2 requires `citation-verifier` to read Öztürk et al. 2018 Table 2/3 "
  "and Nguyen et al. 2021 Table 2 **directly** rather than from a third-party "
  "restatement. **Design 11.4 was rewritten in revision 8 (J6) on exactly this point, "
  "after the measurement reported here:** queried on 2026-12-14, Lacuna's "
  "benchmark endpoint *does* return drug–target-affinity observations for both slugs — "
  "`kiba` resolves to a DTA benchmark (default task "
  "`drug-target-interaction-prediction`, 39 observations, 8 of them tagged "
  "`drug-target-affinity-prediction`), and the `davis` node, although its default task "
  "is video object segmentation, carries 21 `drug-target-affinity-prediction` "
  "observations. So an evidence-backed cohort *is* available to `citation-verifier`. It "
  "is still not usable as a comparison row here, for a different reason: the protocols "
  "are heterogeneous and none of the returned points is the Öztürk et al. 2018 / Nguyen "
  "et al. 2021 published-split protocol our four R6 runs use (the returned points carry "
  "protocol notes such as \"authors' proportional dataset split, not 5-fold\", "
  "\"five-fold cross-validation\" and \"cold-both, mean across 10 folds\"). No number "
  "from it is printed in this file.")
A("")
# NB: `published6` now holds TWO runs per cell (published + superseded), so a dict keyed
# by (dataset, setting) would silently keep one of them. The two sets are read from
# r6_calibration.json's two explicit lists instead.
_kr_m2 = [r for r in conv["per_run"]
          if r["dataset"] == "kiba" and r["regime"] == "random"
          and r["setting"] == "M2_graphdta"]
_sup = {(r["dataset"], r["setting"]): r
        for r in r6.get("superseded_runs_patience_stopped", [])}
_pub = {(r["dataset"], r["setting"]): r for r in r6["runs"]}
_badsup = _sup.get(("kiba", "M2_graphdta"), {})
_badpub = _pub.get(("kiba", "M2_graphdta"), {})
A("**The \"cannot discriminate\" verdict, and where it now attaches.** All R6 runs — "
  "published and superseded alike — are **single, untuned runs at the published centre "
  "of the hyperparameter space** (`params_source = default`, one fold of the publishers' "
  "own split); none is a tuned replication, and the fixed budget does not change that. "
  "The verdict this analyst reached on the 2026-12-13 KIBA `M2_graphdta` row — that it "
  "**cannot discriminate a weak GraphDTA re-implementation on KIBA from one unconverged, "
  "untuned run** — stands exactly as written, and now attaches to the **superseded** row: "
  f"best epoch {_badsup.get('best_epoch')} of {_badsup.get('epochs_run')} with the "
  "training loss still falling, against "
  f"{min(r['epochs_run'] for r in _kr_m2)}–{max(r['epochs_run'] for r in _kr_m2)} epochs "
  f"(best epochs {min(r['best_epoch'] for r in _kr_m2)}–"
  f"{max(r['best_epoch'] for r in _kr_m2)}) for the same architecture on our own KIBA "
  "random folds. The published row for that cell is a different run under a different "
  f"rule: best epoch {_badpub.get('best_epoch')} of {_badpub.get('epochs_run')}, test "
  f"MSE {F(_badpub.get('mse'),6)}, which lands in the same regime as the other three "
  "published rows. **That is a within-run fact about the published run — it is not a "
  "measurement of what the stopping rule did**, and per design 10.2 item 9 no part of "
  "the movement between the two rows may be attributed to the stopping rule.")
A("")
A("Every R6 row, published or superseded, keeps the three disclosures of design 10.2 "
  "item 8: (a) R6 shares the publishers' **split files and hyperparameter centres, not "
  "their training schedule**, and one of the five published training folds is spent on "
  "validation rather than selecting on the test fold; (b) the figures are **untuned**; "
  "(c) the **literature side of the KIBA GraphDTA comparison does not exist yet** — "
  "design 11.2 records GraphDTA on KIBA as `not retrieved`, so that row is "
  "literature-blocked independently of any re-run, and `citation-verifier` must read it "
  "from Nguyen et al. 2021 Table 2. As a cross-check and **not** a substitute, our own "
  f"`kiba/random M2_graphdta` cell trains normally "
  f"({min(r['epochs_run'] for r in _kr_m2)}–{max(r['epochs_run'] for r in _kr_m2)} "
  "epochs, MSE 0.167–0.177), which is evidence that the implementation is not "
  "structurally weak — but it is measured on **our** split and design 11.3 item 1 "
  "forbids reading it against any published number.")
A("")
A("<!-- source: results/r6_calibration.json, results/main_table.csv (regime "
  "`published6`), runs/*published6*/train_log.csv -->")
A("")

# ------------------------------------------- T14 per-cell equal-budget (audit 5 M3)
A("## Table 14 — Equal-budget census per cell: terminal trials and **distinct** "
  "configurations (design 6.4, 10.1 D2)")
A("")
A("| dataset | regime | setting | terminal trials (COMPLETE + PRUNED) | state census | "
  "distinct configurations | duplicated vectors | trials inside duplicate groups | "
  "`budget_equal` (12 terminal) |")
A("|---|---|---|---|---|---|---|---|---|")
for r in sorted(hpocfg["per_cell"], key=lambda x: (x.get("dataset", ""),
                                                   x.get("regime", ""),
                                                   x.get("setting", ""))):
    if not r.get("computable"):
        A(f"| {r['cell']} | — | — | **not computable** | — | — | — | — | — |")
        continue
    mark = "" if r["n_distinct_configurations"] == 12 else "**"
    A(f"| {r['dataset']} | {r['regime']} | {r['setting']} | {r['n_terminal_trials']} | "
      f"{r['state_census']} | {mark}{r['n_distinct_configurations']}{mark} | "
      f"{r['n_duplicated_vectors']} | {r['n_trials_in_duplicate_groups']} | "
      f"{r['budget_equal_12_terminal']} |")
A("")
_hs = hpocfg["summary"]
A(f"All {_hs['n_studies']} studies hold exactly 12 terminal trials, so design 6.4's "
  f"`budget_equal = (COMPLETE + PRUNED) == B` holds everywhere; across the grid "
  f"{_hs['n_terminal_trials_total']} terminal trials cover "
  f"**{_hs['n_distinct_total']} distinct parameter vectors**. Counts in bold are below "
  "12. Read **down a cell**, not across the grid: this is the equal-budget claim the "
  "paper's soundness rests on, and it is a *within-cell* statement (audit 5 item M3). "
  "Design 10.1 D2 printed only the two DeepDTA cells, which understated the issue — the "
  "primary comparator `C1b_rf_ecfp_aac` searched fewer distinct configurations than the "
  "deep models it is compared against **in every one of the six cells**: " +
  "; ".join(f"{d}/{rg} C1b " + str(next(
      x["n_distinct_configurations"] for x in hpocfg["per_cell"]
      if x.get("dataset") == d and x.get("regime") == rg
      and x.get("setting") == "C1b_rf_ecfp_aac"))
      for d in C.DATASETS for rg in C.REGIMES) +
  " against 12 for `M2_graphdta` and `M3_mlp`. The cause differs from D2's: the RF grid "
  "is small and discrete, so a TPE sampler re-proposes points within 12 draws — a "
  "property of the search space, not of the resume path. The direction is conservative "
  "for the \"a shallow learner closes the gap\" claim (the RF is, if anything, "
  "under-tuned relative to its comparators) and mildly anti-conservative for the "
  "random-split \"deep wins\" claims. After the 2026-12-14 re-tuning, "
  f"`kiba_colddrug_M1_deepdta` holds 12 distinct configurations of 12 and the only cell "
  "still short on the DeepDTA side is "
  + ", ".join(f"`{c}` ({n})" for c, n in _hs["cells_below_12_distinct"]
              if "M1_deepdta" in c) + ".")
A("")
A("<!-- source: runs/hpo/*/study.db (42 Optuna studies, read read-only in "
  "analysis/s8_hpo_configs.py) -->")
A("")

# ------------------------------------------ T15 convergence / epoch-floor census
A("## Table 15 — Convergence census: the epoch floor, early checkpoints and the "
  "still-falling training loss (design 6.5, 8.4.1 criterion 2)")
A("")
_cs = conv["census"]
A("| quantity | measured |")
A("|---|---|")
A(f"| trained runs in the grid (runs with an epoch trajectory) | {_cs['n_trained_runs']} |")
A(f"| runs flagged by design 8.4.1 criterion 2 (`best_epoch == 1` ∧ training loss still "
  f"falling) | {_cs['n_flagged_best_epoch_is_first']} |")
A(f"| runs that stopped **exactly** at the design 6.5 30-epoch floor | "
  f"{_cs['n_stopped_exactly_at_30_epoch_floor']} |")
A(f"| runs whose selected checkpoint is within the first five epochs | "
  f"{_cs['n_best_epoch_le_5_any']} |")
A(f"| …of those, with the training loss still falling at the stop | "
  f"{_cs['n_best_epoch_le_5_with_training_loss_still_falling']} |")
A(f"| runs that stopped with `train_mse_still_falling = true` | "
  f"{_cs['n_train_mse_still_falling_at_stop']} of {_cs['n_trained_runs']} |")
A("")
A("**The four published R6 runs are inside these counts and must be read differently.** "
  "Under design 10.2 they are trained on a **fixed 150-epoch budget with early stopping "
  "disabled**, so `train_mse_still_falling = true` there is the *expected* state of a run "
  "that was never allowed to stop, not a diagnostic of under-training; and the § 6.5 "
  "30-epoch floor is moot for them. The four superseded patience-stopped R6 runs are also "
  "still in `per_fold.csv` and therefore in these counts. Neither set enters any cell of "
  "the main grid, and no primary test touches them.")
A("")
A("Every run with a checkpoint inside the first five epochs, named as design 8.4.1 "
  "requires:")
A("")
A("| run id | dataset / regime / arm | setting | fold | best epoch / epochs run | "
  "train MSE first → last | val MSE at best → at last | test MSE |")
A("|---|---|---|---|---|---|---|---|")
for r in sorted([x for x in conv["per_run"] if x["best_epoch_le_5"]],
                key=lambda x: (x["dataset"], x["regime"], x["setting"], x["fold"])):
    A(f"| `{r['run_id']}` | {r['dataset']} / {r['regime']}"
      f"{' / ' + r['arm'] if r['arm'] else ''} | {r['setting']} | {r['fold']} | "
      f"{r['best_epoch']} / {r['epochs_run']} | {F(r['train_mse_first'],4)} → "
      f"{F(r['train_mse_last'],4)} | {F(r['val_mse_at_best'],4)} → "
      f"{F(r['val_mse_last'],4)} | {F(r['mse'],6)} |")
A("")
A("Where the 30-epoch floor binds, by cell (main-grid cells only; a cell absent from "
  "this list had no fold stop at the floor):")
A("")
A("| dataset | regime | setting | folds that stopped at the 30-epoch floor |")
A("|---|---|---|---|")
_fl = {}
for r in conv["per_run"]:
    if r["stopped_at_epoch_floor"] and r["arm"] is None and r["regime"] in C.REGIMES:
        _fl.setdefault((r["dataset"], r["regime"], r["setting"]), []).append(r["fold"])
for (d_, rg_, st_), fs in sorted(_fl.items()):
    A(f"| {d_} | {rg_} | {st_} | {sorted(fs)} ({len(fs)} of 5) |")
A("")
A("Two of these deserve to be read next to the claims they support: **every one of the "
  "five `davis/coldtarget M3_mlp` folds** stopped at the floor, and 3 of 5 "
  "`davis/colddrug M1_deepdta` folds did. Neither cell is flagged by design 8.4.1 — in "
  "both, validation improvement had stalled while the training loss fell, which is what "
  "early stopping is for — but a reader comparing those cells against the RF is entitled "
  "to know that their epoch budgets were decided by the floor rather than by patience.")
A("")
A("**One degenerate fold survived the `kiba/colddrug M1_deepdta` re-run.** Fold 4 again "
  "selected `best_epoch = 3` of 30 with the training loss still falling; the other four "
  "folds now select epochs 65, 34, 55 and 82 (they were 34, 2, 2 and 30 before the "
  "re-run). Table 16 quantifies that fold's influence on the cell mean **as a "
  "diagnostic**.")
A("")
A("<!-- source: results/per_fold.csv + runs/*/train_log.csv via analysis/s9_convergence.py -->")
A("")

# ------------------------------------------------- T16 fold-influence diagnostic
A("## Table 16 — Leave-one-fold-out **diagnostic** for `kiba/colddrug M1_deepdta` "
  "(never a published mean)")
A("")
A("| left-out fold | its best epoch | its test MSE | published all-folds mean ± SD | "
  "mean ± SD without that fold | shift |")
A("|---|---|---|---|---|---|")
for r in conv["fold_influence"]:
    A(f"| {r['left_out_fold']} | {r['left_out_best_epoch']} | "
      f"{F(r['left_out_mse'],6)} | {F(r['published_all_folds_mean'],6)} ± "
      f"{F(r['published_all_folds_sd'],6)} | {F(r['leave_one_out_mean'],6)} ± "
      f"{F(r['leave_one_out_sd'],6)} | {r['shift']:+.6f} |")
A("")
A("**This table is a diagnostic and none of its rows is an alternative result.** Design "
  "8.4.1 G5 forbids publishing a mean over folds filtered on an outcome-correlated "
  "criterion — dropping the fold whose checkpoint came early is exactly that, because "
  "that fold is also the worst-scoring one. The table is printed so a reader can see the "
  "size of the dependence: the one surviving degenerate fold (fold 4, best epoch 3) moves "
  "the cell mean by the amount in its row, and every other fold moves it by a comparable "
  "amount in the opposite direction. The published number remains the all-folds mean.")
A("")
A("<!-- source: results/per_fold.csv via analysis/s9_convergence.py -->")
A("")

(C.RESULTS / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"results/tables.md: {len(L)} lines")
