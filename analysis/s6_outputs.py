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
try:
    taub = J("tau_bootstrap.json")
except FileNotFoundError:
    taub = []

a5csv = C.pl.read_csv(C.RESULTS / "a5_decomposition.csv")


def a5_gate(r):
    """The full design 8.4.2 five-condition gate, applied at the POOLED level.

    `stats.nu_share_interval` decides condition 3 only (that is its documented scope),
    so conditions 1, 2, 4 and 5 are checked here from the per-fold columns of
    results/a5_decomposition.csv rather than assumed to hold.
    """
    fails = []
    if not all(bool(x) for x in r["all_arms_beat_constant_on_E_per_fold"]):
        bad = [i for i, x in enumerate(r["all_arms_beat_constant_on_E_per_fold"])
               if not x]
        fails.append(f"condition 1 (an arm does not beat its constant predictor on "
                     f"E(k) by the 1 % margin) fails in fold(s) {bad}")
    if r["parent_cold_cell_quarantined"]:
        fails.append("condition 2 (the parent main-grid cold cell is quarantined under "
                     "design 8.4.1)")
    if not r["t_e_gate_passes"]:
        fails.append("condition 3 (T_E's BCa interval does not exclude 0)")
    if not (abs(r["identity_residual_point"]) < 1e-9):
        fails.append("condition 4 (identity residual >= 1e-9)")
    if r["n_units_pooled"] < 30:
        fails.append(f"condition 5 (n_units = {r['n_units_pooled']} < 30)")
    return (not fails), "; ".join(fails)
nc = json.loads((C.RESULTS / "noise_ceiling.json").read_text(encoding="utf-8"))
r6 = json.loads((C.RESULTS / "r6_calibration.json").read_text(encoding="utf-8"))
dil = json.loads((C.RESULTS / "duplicate_input_leakage.json").read_text(encoding="utf-8"))
ai = json.loads((C.RESULTS / "aggregate_integrity.json").read_text(encoding="utf-8"))
QI = C.quarantine_index()
TAU7 = list(S.TAU_SETTINGS)
F = C.fmt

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
    q = "" if not r["quarantined"] else (
        f"QUARANTINED under design 8.4.1 ({r['n_failed_folds']}/"
        f"{r['n_folds_present']} folds flagged): this pooled MSE is a diagnostic, not a "
        "publishable model result")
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

for r in a5p:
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
    ok, why = a5_gate(r)
    rows.append(row(
        analysis="a5_decomposition", design_ref="design.md 8.4.2 / 8.5.5",
        dataset=r["dataset"], control=r["control"], setting_a=r["setting"],
        metric="mse", effect_size_name="nu_share_pooled",
        effect_size=r["nu_share_pooled"] if ok else None,
        estimate=r["nu_share_pooled"] if ok else None,
        ci_low=(r["nu_share_pooled_ci"][0] if (ok and r["nu_share_pooled_ci"]) else None),
        ci_high=(r["nu_share_pooled_ci"][1] if (ok and r["nu_share_pooled_ci"]) else None),
        ci_method=r["nu_share_pooled_ci_method"] if ok else None,
        is_primary=False, tier="secondary",
        consumes_alpha=False, unit=r["unit"], n_units=r["n_units_pooled"],
        gate_passes=ok,
        gate_reason=("all five design 8.4.2 conditions hold" if ok else
                     "SUPPRESSED: " + why),
        notes=(f"per-fold nu_share = {r['nu_share_per_fold']}; spread="
               f"{F(r['nu_share_fold_spread'],4)}; folds above 1.0 (negative delta)="
               f"{r['nu_share_n_above_one']}; folds suppressed by the design 8.4.2 gate="
               f"{3 - r['nu_share_n_reported_folds']}" +
               ("" if ok else f"; the pooled value computed before the gate was applied "
                              f"is {F(r['nu_share_pooled'],4)} and is NOT reportable"))))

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
        trainable = [s for s in TAU7 if not (ds, rg, None, s) in QI]
        vals = sorted((abs_ix[(ds, rg, s)]["fold_mse_mean"], s) for s in trainable)
        best = vals[0][1] if vals else None
        second = vals[1][1] if len(vals) > 1 else None
        A("| setting | fold MSE mean ± SD (5 folds) | pooled MSE | BCa 95 % CI | "
          "n_units | CI (concordance) | const-predictor floor | noise floor | status |")
        A("|---|---|---|---|---|---|---|---|---|")
        for s in TAU7 + ["Z1_constant", "Z2_nn_copy"]:
            r = abs_ix[(ds, rg, s)]
            q = QI.get((ds, rg, None, s))
            name = s
            if s == best:
                name = f"**{s}**"
            elif s == second:
                name = f"<u>{s}</u>"
            if q:
                status = (f"**QUARANTINED** (design 8.4.1, {q['n_failed_folds']}/"
                          f"{q['n_folds_present']} folds flagged "
                          "`does_not_beat_constant_predictor_on_val`) — no mean is "
                          "published")
                mean_cell = pooled = ci = cim = "— (absent)"
            else:
                status = ("analytic reference (design 8.3, exempt from 8.4.1)"
                          if s.startswith("Z") else "")
                mean_cell = f"{F(r['fold_mse_mean'],6)} ± {F(r['fold_mse_sd'],6)}"
                pooled = F(r["pooled_mse"], 6)
                ci = f"[{F(r['ci_low'],6)}, {F(r['ci_high'],6)}]"
                cim = F(r["ci_mean"], 4)
            A(f"| {name} | {mean_cell} | {pooled} | {ci} | {r['n_units']} | "
              f"{cim} | {F(r['const_floor_mse_mean'],6)} | "
              f"{F(r['noise_floor_mse_mean'],6)} | {status} |")
        A("")
A("**Bold** = best mean MSE among the seven trainable settings of the cell; "
  "<u>underlined</u> = second best. Quarantined cells are shown as absent with their "
  "reason and are never ranked (design 8.4.1 G5: the mean is never taken over "
  "surviving folds). `Z1_constant` and `Z2_nn_copy` are analytic references, not "
  "ranked settings (design 7.5 / 8.3).")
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
n_reject_holm = n_reject_bh = 0
for m in meta:
    if not m["is_primary"]:
        continue
    n += 1
    r = holm[(m["dataset"], m["regime"], m["setting_a"], m["setting_b"])]
    flags = []
    if m["quarantine_note"]:
        flags.append("QUARANTINED-SETTING")
    if m["d2_note"]:
        flags.append("D2-UNDERSEARCHED-DEEPDTA")
    if r["reject_holm"]:
        n_reject_holm += 1
    if r["reject_bh"]:
        n_reject_bh += 1
    A(f"| {n} | {m['dataset']} | {m['regime']} | {m['setting_a']} | {m['setting_b']} | "
      f"{m['estimate']:+.6f} | [{m['ci_low']:+.6f}, {m['ci_high']:+.6f}] | "
      f"{F(m['p_value'],5)} | {F(r['p_adj_holm'],5)} | {r['reject_holm']} | "
      f"{F(r['p_adj_bh'],5)} | {r['reject_bh']} | {F(m['cliffs_delta'],4)} "
      f"({m['cliffs_magnitude']}) | {F(m['d_pooled'],3)} | {m['n_units']} | "
      f"{', '.join(flags) if flags else '—'} |")
A("")
A(f"All 36 tests were computed. Holm rejects {n_reject_holm}/36 at α = 0.05 within "
  f"cells; BH rejects {n_reject_bh}/36 across the family. The family and its comparators "
  "were pinned in design revision 5 (F2: `C1` = `C1b_rf_ecfp_aac`; F3: the matched "
  "single-view control = `C2_ligand_only` in all six cells), i.e. **before** any grid "
  "run existed, so no pairing was resolved after seeing these numbers.")
A("")
A("`QUARANTINED-SETTING` marks a test in which at least one side is a cell quarantined "
  "under design 8.4.1; the interval is computed from all five folds (never from "
  "survivors), but under design 8.4.1 such a cell publishes no model-level number, so "
  "the row may not be reported as a performance claim. `D2-UNDERSEARCHED-DEEPDTA` marks "
  "the two cells of design 10.1 D2 (`kiba/colddrug` 9 and `kiba/random` 8 distinct "
  "configurations of B = 12); the bias understates DeepDTA, i.e. it points toward this "
  "paper's own hypothesis, and the caveat must appear in the same paragraph as any "
  "claim built on those rows.")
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
      f"{F(m['p_value'],5)} | {F(m['cliffs_delta'],4)} | {m['n_units']} | "
      "secondary (pre-registered, design 7.3.3) |")
for r in z2x:
    A(f"| {r['dataset']} | {r['regime']} | {r['setting_a']} | {r['setting_b']} | "
      f"{r['estimate']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | "
      f"{F(r['p_value'],5)} | {F(r['cliffs_delta'],4)} | {r['n_units']} | "
      "**exploratory** (not pre-registered) |")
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
  "**cell** is quarantined — those enter as a ranking input only and their MSE is not "
  "published as a model result. The `excl_quarantined_settings` variant is the "
  "sensitivity analysis and is exploratory, because dropping a setting after seeing "
  "which cells the gate caught changes the ranked set.")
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
        q = {rg: ((ds, rg, None, s) in QI) for rg in C.REGIMES}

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
  "whose setting is quarantined in either regime are printed as absent rather than "
  "computed.")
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
    ok, why = a5_gate(r)
    nsp = F(r["nu_share_pooled"], 4) if ok else "**suppressed**"
    nspci = ("suppressed" if (not ok or not r["nu_share_pooled_available"])
             else f"[{F(r['nu_share_pooled_ci'][0],4)}, "
                  f"{F(r['nu_share_pooled_ci'][1],4)}]")
    A(f"| {r['dataset']} | {r['control']} | {r['setting']} | "
      f"{r['T_E']['estimate']:+.6f} | [{r['T_E']['ci_low']:+.6f}, "
      f"{r['T_E']['ci_high']:+.6f}] | {r['nu']['estimate']:+.6f} | "
      f"[{r['nu']['ci_low']:+.6f}, {r['nu']['ci_high']:+.6f}] | "
      f"{r['delta']['estimate']:+.6f} | [{r['delta']['ci_low']:+.6f}, "
      f"{r['delta']['ci_high']:+.6f}] | {nsp} | {nspci} | "
      f"{r['n_units_pooled']} / {r['n_units_per_fold']} | "
      f"{'pass' if ok else 'FAIL — ' + why} | "
      f"{r['identity_residual_point']:.1e} |")
A("")
A("The `T_E gate` column reports the **full five-condition gate of design 8.4.2** "
  "applied at the pooled level, not only condition 3: `stats.t_e_gate` decides "
  "condition 3 (T_E bounded away from 0 by a BCa interval) and conditions 1, 2, 4 and 5 "
  "are checked here from the per-fold columns of `results/a5_decomposition.csv`. Where "
  "the gate fails, `ν_share` is suppressed and only ν and δ in absolute units are "
  "reportable, exactly as design 8.4.2 requires.")
A("All three arms are scored on the same evaluation pairs `E(k)`, so ν + δ = T_E is "
  "exact by construction; the residual column is the measured confirmation (identity "
  "residual 0 at the point estimate and over every bootstrap replicate). The inference "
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
tot_above, tot_rep = 0, 0
for r in a5p:
    v = r["nu_share_per_fold"]
    cells = [("suppressed" if x is None else f"{x:.4f}") for x in v]
    tot_above += r["nu_share_n_above_one"]
    tot_rep += r["nu_share_n_reported_folds"]
    ok, _ = a5_gate(r)
    A(f"| {r['dataset']} | {r['control']} | {r['setting']} | {cells[0]} | {cells[1]} | "
      f"{cells[2]} | {F(r['nu_share_fold_spread'],4)} | "
      f"{r['nu_share_n_above_one']} | {3 - r['nu_share_n_reported_folds']} | "
      f"{F(r['nu_share_pooled'],4) if ok else '**suppressed**'} |")
A("")
A(f"Across the 48 `(dataset, control, fold, setting)` rows of "
  f"`results/a5_decomposition.csv`, {tot_rep} report a `ν_share` and 4 are suppressed by "
  f"the design 8.4.2 five-condition gate; **{tot_above} of the reported values exceed "
  "1.0**, which means δ < 0 — the WARM arm scored *worse* than the FULL arm on `E(k)`, "
  "so more than the whole shared-evaluation gap is attributed to novelty. The extreme "
  "case is `davis/C1/M2_graphdta`, whose three folds give 0.5083, 0.0012 and 0.0307: a "
  "range of 0.507 on a quantity bounded in [0, 1] for the interpretation the design "
  "wants to give it. **A single per-cell `ν_share` is therefore not defensible as a "
  "stable quantity**; the pooled value in the last column is a ratio of pooled "
  "differences, not a summary of the three fold values, and ν and δ in absolute units "
  "(Table 6) are the reportable form. Design 8.2.2 already restricts any \"ν explains "
  "X % of the collapse\" claim to T_E with the reconciliation row visible; these "
  "numbers show that even that restricted claim cannot be made per fold.")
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
A("## Table 9 — Quarantined cells (design 8.4.1): reported as absent, with the reason")
A("")
A("| dataset | regime | arm | setting | folds flagged | folds present | "
  "design 8.4.1 granularity rule | reason | run ids |")
A("|---|---|---|---|---|---|---|---|---|")
for c in sorted(ai["quarantined_cells"], key=lambda x: (x["dataset"], x["regime"],
                                                        x["setting"])):
    maj = c["n_failed_folds"] > c["n_folds_present"] // 2
    rule = ("majority flagged → **no mean at all** (as implemented)" if maj else
            "1…⌊n/2⌋ flagged → design 8.4.1 G5 prescribes the **all-folds mean plus "
            "`n_folds_flagged`**, but `main_table.csv` omits the row entirely — a "
            "DEVIATION, conservative in direction")
    A(f"| {c['dataset']} | {c['regime']} | {c['arm'] or '—'} | {c['setting']} | "
      f"{c['n_failed_folds']} | {c['n_folds_present']} | {rule} | "
      "`does_not_beat_constant_predictor_on_val` | "
      f"`{c['run_ids'].split(';')[0]}` … ({len(c['run_ids'].split(';'))} runs) |")
A("")
A("`results/training_failures.csv` holds 28 rows — every fold of the six quarantined "
  "cells — of which **15 carry `training_failure = true`**, all with the single reason "
  "`does_not_beat_constant_predictor_on_val`. **Not one** fold anywhere "
  "in the grid is flagged `best_epoch_is_first_while_training_loss_still_falling`, "
  "i.e. the design 6.5 epoch floor is not manufacturing collapse out of unconverged "
  "optimisation — which is the failure mode design 8.4.1 exists to separate from a "
  "genuine floor-bound cell.")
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
  f"`{ai['commits'][0][:7]}`, `{ai['commits'][1][:7]}` — verified by `git diff "
  "--name-only` to differ in `design.md` only (70 insertions, 0 deletions); no file "
  "under `src/`, `configs/` or `tests/` differs, and every `main_table.csv` row carries "
  "`n_commits = 1`, i.e. no cell mixes code generations |")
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
A("## Table 13 — R6 calibration on the publishers' own 6-fold split files")
A("")
A("| dataset | setting | MSE | CI | r_m² | Pearson | Spearman | Kendall τ-b | "
  "literature value | run id |")
A("|---|---|---|---|---|---|---|---|---|---|")
for r in r6["runs"]:
    A(f"| {r['dataset']} | {r['setting']} | {F(r['mse'],6)} | {F(r['ci'],6)} | "
      f"{F(r['rm2'],4)} | {F(r['pearson'],4)} | {F(r['spearman'],4)} | "
      f"{F(r['kendall_tau_b'],4)} | **[PLACEHOLDER — to be filled by "
      "`citation-verifier` from the original paper's own table]** | `{}` |"
      .format(r["run_id"]))
A("")
A("**These four runs are the only figures in this study that are legitimately "
  "comparable to published Davis/KIBA numbers**, because they use the publishers' own "
  "split files (design 11.3 item 3). No literature value is printed here on purpose: "
  "design 11.3 item 2 requires `citation-verifier` to read Öztürk et al. 2018 Table 2/3 "
  "and Nguyen et al. 2021 Table 2 **directly** rather than from a third-party "
  "restatement, and design 11.4 records that Lacuna's benchmark graph contains no "
  "Davis/KIBA drug–target-affinity cohort at all (`search_benchmarks(\"Davis\")` returns "
  "only the video-object-segmentation DAVIS family), so no evidence-backed cohort can "
  "supply them either. One measured fact belongs beside the placeholder when it is "
  "filled: on the published KIBA split `M2_graphdta` scored MSE 0.591461 with "
  "CI 0.679095 against that split's constant-predictor floor of 0.679666 — it beats the "
  "floor by only 13.0 %, while the same architecture reaches MSE 0.171278 and CI 0.8662 "
  "under our own 5-fold random split (Table 1). **The R6 calibration therefore does not "
  "establish that our GraphDTA re-implementation is in the published regime on KIBA**, "
  "which is exactly the risk design 10 R6 was written to detect, and every KIBA "
  "GraphDTA statement inherits that caveat. The other three R6 runs (Davis M1 "
  "MSE 0.242675 / CI 0.885724 against a floor of 0.801547, Davis M2 MSE 0.325152, KIBA "
  "M1 MSE 0.198710 / CI 0.851797) sit far below their floors.")
A("")
A("<!-- source: results/r6_calibration.json, results/main_table.csv (regime "
  "`published6`) -->")
A("")

(C.RESULTS / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"results/tables.md: {len(L)} lines")
