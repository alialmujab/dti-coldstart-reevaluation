"""
test_stats.py -- real tests for src/stats.py (design.md section 7, 8.4.2, 8.5.5).

Discipline followed here, after the auditor dropped three tautological tests from this
project (one of them asserted `a - c = (a-b) + (b-c)` on synthetic arrays without ever
calling the code under test):

  * every expectation is either hand-computed from the definition, cross-checked against
    an INDEPENDENT implementation (metrics.py's pinned CI, SciPy's BH, the published
    Nemenyi q-table value), or a behavioural property that a plausible bug breaks;
  * the T_E gate is tested in BOTH directions -- it must FAIL when the interval contains
    zero, which is the whole point of design 8.4.2 condition 3;
  * nothing is written to `results/`; the only files written are tiny synthetic parquets
    in the test's own tmp_path, and they are named `SYNTHETIC_*` so they can never be
    mistaken for a run.

No real run exists yet (the grid has not been executed), so no test here asserts
anything about model performance.
"""

import numpy as np
import pytest
from scipy import stats as sps

import metrics as M
import stats as S


# =============================================================== CI shortcut identity
def test_the_bootstrap_ci_shortcut_equals_the_pinned_definition_with_heavy_ties():
    """`stats._ci` must equal `metrics.concordance_index` (design 1.3) exactly.

    Two different algorithms: metrics.py counts concordant/tied pairs with a Fenwick
    tree; stats.py uses CI = 0.5*(1 + (P-Q)/Z) with P-Q from SciPy's Kendall tau-b. The
    data below is a miniature Davis -- a large censored mass at y = 5 (tied LABELS,
    excluded from Z) and deliberately rounded predictions (tied PREDICTIONS, scoring
    0.5) -- i.e. exactly the two places where the identity could break.
    """
    rng = np.random.default_rng(7)
    y = np.concatenate([np.full(120, 5.0), rng.uniform(5.0, 10.0, 80)])
    f = np.round(rng.normal(6.0, 1.0, y.size), 1)
    fast = S._ci(y, f)
    pinned = M.concordance_index(y, f)
    assert fast == pytest.approx(pinned, abs=1e-12)
    # and it is not a degenerate 0.5/1.0 case that any formula would hit
    assert 0.2 < pinned < 0.8


def test_ci_shortcut_handles_the_two_degenerate_cases_like_metrics_py():
    # constant prediction -> every comparable pair ties -> CI = 0.5 exactly
    y = np.array([5.0, 5.0, 6.0, 7.0, 9.0])
    assert S._ci(y, np.full(5, 3.3)) == pytest.approx(0.5)
    assert M.concordance_index(y, np.full(5, 3.3)) == pytest.approx(0.5)
    # no comparable pair at all (all labels identical) -> nan on both sides
    assert np.isnan(S._ci(np.full(6, 5.0), np.arange(6.0)))
    assert np.isnan(M.concordance_index(np.full(6, 5.0), np.arange(6.0)))


def test_validate_ci_identity_raises_when_the_two_disagree(monkeypatch):
    """The runtime guard must be able to fire -- otherwise it certifies nothing."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    f = np.array([1.0, 3.0, 2.0, 4.0])
    S.validate_ci_identity(y, f)                      # agrees on the honest code
    monkeypatch.setattr(M, "concordance_index", lambda *a, **k: 0.123456)
    try:
        with pytest.raises(AssertionError):
            S.validate_ci_identity(y, f)
    finally:
        monkeypatch.undo()          # the minipytest shim has no automatic teardown
    S.validate_ci_identity(y, f)    # and the patch really is gone again


# ======================================================================= float64 rule
def test_float32_labels_are_refused():
    """design 1.3: float32 merges KIBA labels and silently changes Z."""
    with pytest.raises(TypeError):
        S.assert_float64(np.array([1.0, 2.0], dtype=np.float32))
    out = S.assert_float64([1, 2, 3])
    assert out.dtype == np.float64


def test_float32_in_a_kiba_like_column_really_does_merge_labels():
    """Justifies the rule rather than assuming it: distinct KIBA-scale values that
    float32 cannot separate collapse, which moves pairs out of Z."""
    y64 = np.array([11.100000001, 11.100000002, 12.0], dtype=np.float64)
    assert np.unique(y64).size == 3
    assert np.unique(y64.astype(np.float32)).size == 2
    z64 = M.ci_components(y64, np.array([1.0, 2.0, 3.0]))["Z"]
    z32 = M.ci_components(y64.astype(np.float32).astype(np.float64),
                          np.array([1.0, 2.0, 3.0]))["Z"]
    assert z64 == 3 and z32 == 2


# ================================================================ cluster resampling
def test_cluster_resampler_draws_whole_units_only():
    """design 7.1 step 3: "keeping all pairs belonging to a drawn unit"."""
    units = np.array(["d1"] * 3 + ["d2"] * 5 + ["d3"] * 2)
    ci = S.ClusterIndex(units)
    assert ci.n_units == 3 and ci.n_pairs == 10
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = ci.draw(rng)
        drawn_units = units[idx]
        # every drawn unit must appear with its FULL multiset of pairs
        for u in set(drawn_units.tolist()):
            k = (drawn_units == u).sum()
            size = (units == u).sum()
            assert k % size == 0, f"unit {u} appears {k} times, not a multiple of {size}"
            # and the actual pair indices must be complete copies of that unit's block
            own = set(np.flatnonzero(units == u).tolist())
            got = idx[drawn_units == u]
            assert set(got.tolist()) == own
        # the resample is built from whole blocks: its size is a sum of unit sizes
        per_unit = {u: (drawn_units == u).sum() for u in set(drawn_units.tolist())}
        assert idx.size == sum(per_unit.values())
        assert sum(v // (units == u).sum() for u, v in per_unit.items()) == ci.n_units


def test_pair_level_units_degenerate_to_the_iid_bootstrap():
    units = np.array([f"p{i}" for i in range(20)])
    ci = S.ClusterIndex(units)
    idx = ci.draw(np.random.default_rng(1))
    assert idx.size == 20                      # n pairs in, n pairs out
    assert idx.min() >= 0 and idx.max() < 20


def test_leave_block_out_removes_exactly_that_units_pairs():
    units = np.array(["a", "a", "b", "c", "c", "c"])
    ci = S.ClusterIndex(units)
    b = int(np.flatnonzero(ci.unit_names == "b")[0])
    kept = ci.without(np.array([b]))
    assert sorted(kept.tolist()) == [0, 1, 3, 4, 5]


# ===================================================================== the bootstrap
def test_delta_mse_is_exact_and_the_interval_is_degenerate_when_errors_are_constant():
    """Hand-computed: f_a = y + 0.1 -> MSE 0.01; f_b = y + 0.3 -> MSE 0.09.

    Delta = 0.01 - 0.09 = -0.08 on every resample, so a correct bootstrap must return
    exactly -0.08 with a zero-width interval and a two-sided p at its floor.
    """
    rng = np.random.default_rng(3)
    y = rng.uniform(5, 10, 200)
    units = np.repeat([f"d{i}" for i in range(20)], 10)
    out = S.paired_bootstrap(y, y + 0.1, y + 0.3, units, metrics=("mse",),
                             n_resamples=300, seed=11)
    r = out["mse"]
    assert r.estimate == pytest.approx(-0.08, abs=1e-12)
    assert r.ci_low == pytest.approx(-0.08, abs=1e-9)
    assert r.ci_high == pytest.approx(-0.08, abs=1e-9)
    assert r.n_units == 20 and r.n_pairs == 200
    assert r.p_value == pytest.approx(2.0 / 301.0, abs=1e-9)


def test_bootstrap_interval_contains_zero_under_a_true_null_and_excludes_it_for_a_real_effect():
    rng = np.random.default_rng(5)
    y = rng.uniform(5, 10, 400)
    units = np.repeat([f"d{i}" for i in range(40)], 10)
    # null: both models get independent noise of the same size
    null = S.paired_bootstrap(y, y + rng.normal(0, .5, 400), y + rng.normal(0, .5, 400),
                              units, metrics=("mse",), n_resamples=600, seed=2)["mse"]
    assert null.ci_low < 0 < null.ci_high
    assert null.excludes_zero is False
    assert null.p_value > 0.05
    # real effect: B's noise is four times larger
    eff = S.paired_bootstrap(y, y + rng.normal(0, .5, 400), y + rng.normal(0, 2.0, 400),
                             units, metrics=("mse",), n_resamples=600, seed=2)["mse"]
    assert eff.estimate < 0                     # A has the smaller MSE
    assert eff.ci_high < 0 and eff.excludes_zero is True
    assert eff.p_value < 0.01


def test_cluster_bootstrap_is_wider_than_the_iid_bootstrap_when_errors_are_clustered():
    """The scientific reason design 7.1 exists: "pointwise squared errors are NOT
    independent ... a plain Wilcoxon over ~6,000 test pairs would be anti-conservative".

    Here the error difference is CONSTANT within a drug and varies across drugs, so the
    effective sample size is 12 drugs, not 600 pairs. Resampling pairs must therefore
    understate the uncertainty; resampling drugs must not.
    """
    rng = np.random.default_rng(13)
    n_units, per = 12, 50
    unit_offset = rng.normal(0, 0.8, n_units)
    units = np.repeat([f"d{i}" for i in range(n_units)], per)
    y = rng.uniform(5, 10, n_units * per)
    f_a = y + np.repeat(unit_offset, per)        # whole-drug bias
    f_b = y.copy()
    drug = S.paired_bootstrap(y, f_a, f_b, units, metrics=("mse",),
                              n_resamples=800, seed=4)["mse"]
    pair = S.paired_bootstrap(y, f_a, f_b, np.array([f"p{i}" for i in range(y.size)]),
                              metrics=("mse",), n_resamples=800, seed=4)["mse"]
    assert drug.estimate == pytest.approx(pair.estimate, abs=1e-12)   # same point value
    w_drug = drug.ci_high - drug.ci_low
    w_pair = pair.ci_high - pair.ci_low
    assert w_drug > 2.0 * w_pair, (w_drug, w_pair)


def test_bca_equals_the_percentile_interval_when_z0_and_a_are_zero(monkeypatch):
    """Cross-check of the BCa endpoint machinery through two independent routes.

    With z0 = 0 and a = 0 the BCa levels collapse to alpha/2 and 1-alpha/2, so the
    interval must equal the percentile interval computed here directly with np.quantile
    from the replicates the function itself kept.
    """
    rng = np.random.default_rng(17)
    y = rng.uniform(5, 10, 300)
    units = np.repeat([f"d{i}" for i in range(30)], 10)
    f_a = y + rng.normal(0, .5, 300)
    f_b = y + rng.normal(0, .9, 300)

    monkeypatch.setattr(S, "_bca_levels", lambda z0, accel, alpha: (alpha / 2,
                                                                    1 - alpha / 2))
    r = S.paired_bootstrap(y, f_a, f_b, units, metrics=("mse",), n_resamples=400,
                           seed=8, keep_replicates=True)["mse"]
    reps = r.replicates
    assert reps is not None and reps.size == 400
    assert r.ci_low == pytest.approx(float(np.quantile(reps, 0.025)), abs=1e-12)
    assert r.ci_high == pytest.approx(float(np.quantile(reps, 0.975)), abs=1e-12)
    assert r.ci_method.startswith("BCa")
    # the honest route must shift the endpoints away from the plain percentile ones
    # whenever z0/a are non-zero, which is the case this very data produces:
    monkeypatch.undo()
    r2 = S.paired_bootstrap(y, f_a, f_b, units, metrics=("mse",), n_resamples=400,
                            seed=8)["mse"]
    assert np.isfinite(r2.z0) and np.isfinite(r2.accel)
    assert (r2.ci_low, r2.ci_high) != (r.ci_low, r.ci_high)


def test_bootstrap_reports_which_jackknife_produced_the_acceleration():
    """Honesty requirement: the delete-d fallback must be named, not silent."""
    rng = np.random.default_rng(19)
    y = rng.uniform(5, 10, 300)
    units = np.array([f"p{i}" for i in range(300)])
    full = S.paired_bootstrap(y, y + .1, y + rng.normal(0, .4, 300), units,
                              metrics=("mse",), n_resamples=200, seed=6)["mse"]
    assert full.accel_method == "jackknife_units"
    blocked = S.cluster_bootstrap(lambda idx: float(np.mean(y[idx])), units,
                                  n_resamples=200, seed=6, jackknife_max_units=25)
    assert blocked.accel_method == "jackknife_blocks(n=25)"


def test_ci_metric_runs_through_the_bootstrap_and_stays_in_range():
    rng = np.random.default_rng(23)
    y = np.concatenate([np.full(80, 5.0), rng.uniform(5, 10, 120)])
    units = np.repeat([f"t{i}" for i in range(20)], 10)
    out = S.paired_bootstrap(y, y + rng.normal(0, .4, 200), rng.normal(6, 1, 200),
                             units, metrics=("ci",), n_resamples=200, seed=9)
    assert out["_ci_identity_check"]["A"]["agree"] is True
    assert out["_ci_identity_check"]["B"]["agree"] is True
    r = out["ci"]
    assert -1.0 <= r.ci_low <= r.estimate <= r.ci_high <= 1.0
    assert r.estimate > 0           # A (y + small noise) ranks better than pure noise


# ====================================================================== multiplicity
def test_holm_on_hand_computed_p_values():
    """p = [0.001, 0.013, 0.02, 0.05, 0.3], m = 5. By hand:
        0.001*5 = 0.005
        0.013*4 = 0.052
        0.020*3 = 0.060  (already monotone)
        0.050*2 = 0.100
        0.300*1 = 0.300
    At alpha = 0.05 only the first is rejected (0.052 > 0.05 stops the step-down).
    """
    p = [0.001, 0.013, 0.02, 0.05, 0.3]
    got = S.holm_bonferroni(p, labels=list("abcde"), alpha=0.05)
    adj = {r["label"]: r["p_adj_holm"] for r in got}
    assert adj["a"] == pytest.approx(0.005)
    assert adj["b"] == pytest.approx(0.052)
    assert adj["c"] == pytest.approx(0.060)
    assert adj["d"] == pytest.approx(0.100)
    assert adj["e"] == pytest.approx(0.300)
    assert [r["reject_holm"] for r in got] == [True, False, False, False, False]
    # order must be restored, not sorted
    assert [r["label"] for r in got] == list("abcde")


def test_holm_enforces_monotonicity_where_the_raw_product_dips():
    """p = [0.03, 0.031, 0.9]: 0.03*3 = 0.09 but 0.031*2 = 0.062 < 0.09, so the second
    adjusted value must be lifted to 0.09 by the running maximum."""
    got = S.holm_bonferroni([0.03, 0.031, 0.9])
    assert got[0]["p_adj_holm"] == pytest.approx(0.09)
    assert got[1]["p_adj_holm"] == pytest.approx(0.09)
    assert got[2]["p_adj_holm"] == pytest.approx(0.9)


def test_bh_matches_scipy_and_its_hand_computed_rejections():
    p = [0.001, 0.013, 0.02, 0.05, 0.3]
    got = S.benjamini_hochberg(p, alpha=0.05)
    adj = [r["p_adj_bh"] for r in got]
    # hand: p*m/i then running min from the largest -> 0.005, 0.0325, 0.0333, 0.0625, 0.3
    assert adj == pytest.approx([0.005, 0.0325, 1 / 30, 0.0625, 0.3], rel=1e-6)
    assert [r["reject_bh"] for r in got] == [True, True, True, False, False]
    ref = sps.false_discovery_control(p, method="bh")      # independent implementation
    assert adj == pytest.approx(list(ref), rel=1e-9)


def test_the_declared_family_is_exactly_the_pinned_36_of_revision_5():
    """design 7.3.1: the generating rule, rebuilt from the document and compared.

    Not a restatement of the constants: the expected list below is written out from the
    design's own table (M1/M2/M3 vs C1b_rf_ecfp_aac and vs C2_ligand_only, six cells),
    so a future edit that re-points C1 at C1a or makes the control regime-dependent
    fails here.
    """
    expected_pairs = {(m, c) for m in ("M1_deepdta", "M2_graphdta", "M3_mlp")
                      for c in ("C1b_rf_ecfp_aac", "C2_ligand_only")}
    fam = S.declared_family("davis", "random")
    assert len(fam) == 6
    assert {(f["setting_a"], f["setting_b"]) for f in fam} == expected_pairs
    assert all(f["metric"] == "mse" for f in fam)          # MSE only
    assert all(f["tier"] == "primary" and f["consumes_alpha"] for f in fam)
    assert all(f["family"] == "davis|random" for f in fam)
    allcells = S.declared_family_all_cells()
    assert len(allcells) == 36
    assert len({f["family"] for f in allcells}) == 6
    # one control for all three models in every cell, on purpose (design 7.3.2 (2))
    for cell in {f["family"] for f in allcells}:
        rows = [f for f in allcells if f["family"] == cell]
        assert {f["setting_b"] for f in rows} == {"C1b_rf_ecfp_aac", "C2_ligand_only"}
    assert S.C1_PRIMARY == "C1b_rf_ecfp_aac" and S.C1_SECONDARY == "C1a_rf_ecfp"


def test_c1a_and_c3_are_pre_registered_secondary_and_z1_may_carry_no_p_value():
    """design 7.3.2 / 7.3.3: C1a (the #39-analogous row) and C3_target_only are
    secondary, not dropped; the Z1 comparison is not a hypothesis test at all."""
    sec = S.declared_secondary_comparisons("kiba", "coldtarget")
    pairs = {(f["setting_a"], f["setting_b"]): f for f in sec}
    assert ("M3_mlp", "C1a_rf_ecfp") in pairs
    assert ("M1_deepdta", "C3_target_only") in pairs
    assert all(f["tier"] == "secondary" and not f["consumes_alpha"] for f in sec)
    assert pairs[("M2_graphdta", "Z1_constant")]["allows_p_value"] is False
    assert pairs[("M2_graphdta", "Z2_nn_copy")]["allows_p_value"] is True
    # and none of the secondary comparisons is accidentally inside the alpha family
    assert not ({(f["setting_a"], f["setting_b"]) for f in sec} & S.DECLARED_PAIRS)


def test_apply_multiplicity_corrects_within_cells_and_leaves_secondary_rows_alone():
    rows = []
    for cell, ps in (("davis|random", [0.001, 0.04]), ("kiba|coldtarget", [0.002, 0.3])):
        for (a, b), p in zip([("M1_deepdta", "C1b_rf_ecfp_aac"),
                              ("M2_graphdta", "C2_ligand_only")], ps):
            rows.append(S.stats_row(analysis="grouped_bootstrap", family=cell,
                                    setting_a=a, setting_b=b,
                                    p_value=p, is_primary=True, metric="mse"))
    rows.append(S.stats_row(analysis="wilcoxon", family="davis|random", p_value=0.0625,
                            is_primary=False, metric="mse"))
    out = S.apply_multiplicity(rows, alpha=0.05)
    # Holm inside davis|random (m = 2): 0.001*2 = 0.002 ; 0.04*1 = 0.04
    assert out[0]["p_adj_holm"] == pytest.approx(0.002)
    assert out[1]["p_adj_holm"] == pytest.approx(0.04)
    assert out[0]["family_size"] == 2 and out[1]["family_size"] == 2
    # BH over the four primary rows only
    assert out[0]["bh_family_size"] == 4
    assert out[4]["p_adj_holm"] is None and out[4]["p_adj_bh"] is None
    # the secondary Wilcoxon row never consumes alpha
    assert out[4]["is_primary"] is False


def test_a_non_mse_metric_CANNOT_enter_the_holm_family():
    """design 7.3.1: "otherwise the family would be 144 tests and nothing would survive
    Holm". Three independent barriers, each tested:

      1. `stats_row` refuses to even build such a row;
      2. `apply_multiplicity` raises if one reaches it by another route;
      3. `bootstrap_rows` downgrades the CI/Pearson/Spearman rows automatically, so the
         ordinary `compare_from_runs(metrics=("mse","ci",...))` path cannot inflate the
         family by accident.
    """
    pair = {"setting_a": "M1_deepdta", "setting_b": "C1b_rf_ecfp_aac"}
    with pytest.raises(ValueError):
        S.stats_row(analysis="grouped_bootstrap", metric="ci", is_primary=True,
                    p_value=0.01, family="davis|random", **pair)
    smuggled = S.stats_row(analysis="grouped_bootstrap", metric="mse", is_primary=True,
                           p_value=0.01, family="davis|random", **pair)
    smuggled["metric"] = "ci"                      # bypass the constructor
    with pytest.raises(ValueError):
        S.apply_multiplicity([smuggled])
    # and the normal path downgrades rather than raising
    rng = np.random.default_rng(67)
    y = np.concatenate([np.full(60, 5.0), rng.uniform(5, 10, 60)])
    units = np.repeat([f"d{i}" for i in range(12)], 10)
    res = S.paired_bootstrap(y, y + rng.normal(0, .3, 120), y + rng.normal(0, .6, 120),
                             units, metrics=("mse", "ci"), n_resamples=100, seed=1,
                             unit_name="drug")
    rows = S.bootstrap_rows(res, family="davis|colddrug", **pair)
    by_metric = {r["metric"]: r for r in rows}
    assert by_metric["mse"]["is_primary"] is True and by_metric["mse"]["tier"] == "primary"
    assert by_metric["ci"]["is_primary"] is False
    assert by_metric["ci"]["tier"] == "secondary"
    assert by_metric["ci"]["consumes_alpha"] is False
    assert "7.3.1" in by_metric["ci"]["notes"]
    # the mixed set still passes through the correction untouched
    done = S.apply_multiplicity(rows)
    assert done[0]["p_adj_holm"] is not None
    assert all(r["p_adj_holm"] is None for r in done if r["metric"] == "ci")


def test_a_comparison_outside_the_pinned_36_cannot_consume_alpha():
    """design 7.3.1: a family resolved after the runs is not pre-registered."""
    row = S.stats_row(analysis="grouped_bootstrap", metric="mse", is_primary=True,
                      p_value=0.001, family="davis|random",
                      setting_a="M1_deepdta", setting_b="C1a_rf_ecfp")
    with pytest.raises(ValueError):
        S.apply_multiplicity([row])                      # strict by default
    relaxed = S.apply_multiplicity([row], strict=False)  # debug only
    assert relaxed[0]["p_adj_holm"] is not None


def test_a_z1_comparison_can_never_carry_a_p_value():
    """design 7.3.3: the Z1 comparison is not a hypothesis test; failing to beat the
    constant predictor is a TRAINING FAILURE under design 8.4.1, handled there."""
    with pytest.raises(ValueError):
        S.stats_row(analysis="grouped_bootstrap", metric="mse", p_value=0.004,
                    setting_a="M2_graphdta", setting_b="Z1_constant")
    # the effect size alone is fine
    ok = S.stats_row(analysis="effect_size", metric="mse", effect_size=-0.31,
                     effect_size_name="cliffs_delta",
                     setting_a="M2_graphdta", setting_b="Z1_constant")
    assert ok["p_value"] is None
    # and the bootstrap path strips the p-value instead of exploding mid-grid
    rng = np.random.default_rng(71)
    y = rng.uniform(5, 10, 80)
    units = np.repeat([f"d{i}" for i in range(8)], 10)
    res = S.paired_bootstrap(y, y + rng.normal(0, .3, 80), np.full(80, y.mean()),
                             units, metrics=("mse",), n_resamples=100, seed=1,
                             unit_name="drug")
    row = S.bootstrap_rows(res, setting_a="M2_graphdta", setting_b="Z1_constant",
                           family="davis|random")[0]
    assert row["p_value"] is None and row["p_method"] is None
    assert row["is_primary"] is False and np.isfinite(row["estimate"])
    assert "8.4.1" in row["notes"]


# ======================================================== fold-level secondary tests
def test_wilcoxon_at_five_folds_cannot_reach_0_05_and_says_so():
    """design 4.3 / 7.2: the exact two-sided minimum at n = 5 is 0.0625.

    This test verifies the claim numerically (perfect separation in all 5 folds) rather
    than quoting it, and checks the result is labelled secondary.
    """
    a = np.array([0.20, 0.21, 0.22, 0.23, 0.24])
    b = a + 0.10                                 # b worse in every single fold
    out = S.wilcoxon_fold_level(a, b)
    assert out["p_value"] == pytest.approx(0.0625, abs=1e-12)
    assert out["min_attainable_p"] == pytest.approx(0.0625)
    assert out["p_value"] > 0.05                 # the floor really does block 0.05
    assert out["is_primary"] is False
    assert "SECONDARY" in out["floor_note"]
    assert out["n_folds"] == 5 and out["n_nonzero_differences"] == 5


def test_wilcoxon_handles_all_zero_differences_without_pretending_to_test():
    out = S.wilcoxon_fold_level([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert np.isnan(out["p_value"])
    assert out["n_nonzero_differences"] == 0


def test_nemenyi_q_matches_the_published_table_and_cd_shrinks_with_more_blocks():
    """q_0.05 = 2.850 for k = 6 (Demsar 2006, Table 5) -- an external reference value,
    not something this module can produce circularly. CD = q * sqrt(k(k+1)/6N)."""
    cd5 = S.nemenyi_critical_difference(6, 5, alpha=0.05)
    q = cd5 / np.sqrt(6 * 7 / (6 * 5))
    assert q == pytest.approx(2.850, abs=0.01)
    assert cd5 == pytest.approx(2.850 * np.sqrt(1.4), abs=0.02)
    assert S.nemenyi_critical_difference(6, 20, 0.05) < cd5


def test_friedman_average_ranks_are_hand_computed_and_the_result_is_labelled_descriptive():
    """3 folds x 3 settings, lower is better:
        fold0: 0.1 0.2 0.3 -> ranks 1 2 3
        fold1: 0.1 0.3 0.2 -> ranks 1 3 2
        fold2: 0.2 0.1 0.3 -> ranks 2 1 3
       average ranks = (4/3, 2, 8/3)
    """
    X = np.array([[0.1, 0.2, 0.3], [0.1, 0.3, 0.2], [0.2, 0.1, 0.3]])
    out = S.friedman_nemenyi(X, labels=["A", "B", "C"])
    assert out["average_ranks"] == pytest.approx([4 / 3, 2.0, 8 / 3])
    assert out["is_primary"] is False
    assert out["n_blocks"] == 3 and out["k"] == 3
    assert len(out["pairwise"]) == 3
    ac = [p for p in out["pairwise"] if p["a"] == "A" and p["b"] == "C"][0]
    assert ac["rank_difference"] == pytest.approx(4 / 3 - 8 / 3)
    # with 3 blocks nothing can exceed the critical difference
    assert all(not p["exceeds_cd"] for p in out["pairwise"])


def test_friedman_refuses_an_incomplete_block_design():
    X = np.array([[0.1, 0.2], [0.1, np.nan]])
    with pytest.raises(ValueError):
        S.friedman_nemenyi(X)


# ============================================== cross-dataset pooling (design 7.2.1)
def test_a_scale_dependent_quantity_cannot_be_pooled_across_the_two_datasets():
    """design 7.2.1: forbidden with no exception, because Davis is pKd (5.000-10.796)
    and KIBA the shifted integrated score (0.0-17.200) -- "a pooled MSE is not a weak
    result, it is a meaningless number"."""
    folds = {"davis": ([0.30, 0.31, 0.29, 0.33, 0.30], [0.40] * 5),
             "kiba": ([0.20, 0.21, 0.19, 0.22, 0.20], [0.25] * 5)}
    for q in ("mse", "MSE", "rmse", "mae", "delta_mse", "nu", "delta", "T_E",
              "mse_floor", "const_floor_mse"):
        with pytest.raises(ValueError):
            S.pool_scale_free_metric(folds, q)
    # and a quantity nobody declared scale-free is refused too, rather than assumed
    with pytest.raises(ValueError):
        S.pool_scale_free_metric(folds, "rm2")


def test_the_three_permitted_pooling_forms_work_and_no_generic_helper_exists():
    """design 7.2.1 dictates the engineering: "a generic 'pool two datasets' helper must
    not exist, so that the forbidden operation has no convenient implementation"."""
    import inspect

    # 1. scale-free metric: CI over the 10 fold values
    ci = {"davis": ([0.80, 0.81, 0.79, 0.82, 0.80], [0.70] * 5),
          "kiba": ([0.75, 0.76, 0.74, 0.77, 0.75], [0.68] * 5)}
    out = S.pool_scale_free_metric(ci, "ci")
    assert out["n_observations"] == 10 and out["pooling_form"] == "scale_free_metric"
    assert out["consumes_alpha"] is False and out["tier"] == "secondary"
    # the ten paired differences are .10 .11 .09 .12 .10 | .07 .08 .06 .09 .07
    assert out["median_difference"] == pytest.approx(0.09, abs=1e-9)
    assert out["wilcoxon"]["is_primary"] is False

    # 2. sign test: 7 of 10 folds favour A, and the magnitudes are irrelevant
    mse = {"davis": ([0.30, 0.31, 0.29, 0.33, 0.50], [0.40] * 5),
           "kiba": ([0.20, 0.21, 0.19, 0.30, 0.30], [0.25] * 5)}
    sign = S.sign_test_across_datasets(mse)
    assert sign["n_effective"] == 10
    assert sign["n_b_higher_mse"] == 7 and sign["n_a_higher_mse"] == 3
    assert sign["p_value"] == pytest.approx(
        float(sps.binomtest(3, 10, 0.5).pvalue))
    # scale-free by construction: multiplying ONE dataset's values by 100 (a unit
    # change) must not move the statistic at all
    scaled = {"davis": ([v * 100 for v in mse["davis"][0]],
                        [v * 100 for v in mse["davis"][1]]),
              "kiba": mse["kiba"]}
    assert S.sign_test_across_datasets(scaled)["p_value"] == sign["p_value"]

    # 3. within-fold ratio, floor-normalised (the preferred form)
    ratio = S.pool_fold_ratios({"davis": ([0.40] * 5, [0.80] * 5),
                                "kiba": ([0.35] * 5, [0.70] * 5)},
                               kind="floor_normalised")
    assert ratio["median_ratio"] == pytest.approx(0.5)
    assert ratio["geometric_mean"] == pytest.approx(0.5)
    assert ratio["pooling_form"] == "fold_ratio:floor_normalised"
    with pytest.raises(ValueError):
        S.pool_fold_ratios({"davis": ([0.4], [0.0])}, kind="floor_normalised")

    # no generic pooling function exists, and the exported list is exhaustive
    assert S.POOLING_PERMITTED == ("pool_scale_free_metric",
                                   "sign_test_across_datasets", "pool_fold_ratios")
    pool_like = {n for n, o in vars(S).items()
                 if callable(o) and not n.startswith("_")
                 and any(k in n.lower() for k in
                         ("pool", "aggregate", "combine", "merge", "across_dataset"))}
    # the only pooling-capable callables are the three permitted forms plus the guard
    assert pool_like <= set(S.POOLING_PERMITTED) | {"assert_poolable"}
    assert "pool_scale_free_metric" in pool_like
    assert callable(S.sign_test_across_datasets)
    # every permitted entry really is a function, and each one gates on the quantity
    for name in S.POOLING_PERMITTED:
        assert inspect.isfunction(getattr(S, name))


# ======================================================================= effect sizes
def test_cliffs_delta_hand_computed_small_example():
    """x = [1,2,3], y = [2,2,5]. The nine comparisons:
        1<2, 1<2, 1<5                      -> 3 x "x less"
        2=2, 2=2, 2<5                      -> 2 ties, 1 "x less"
        3>2, 3>2, 3<5                      -> 2 "x greater", 1 "x less"
       greater = 2, less = 5, ties = 2 -> delta = (2-5)/9 = -1/3
    """
    out = S.cliffs_delta([1, 2, 3], [2, 2, 5])
    assert out["n_x_greater"] == 2 and out["n_x_less"] == 5 and out["n_ties"] == 2
    assert out["delta"] == pytest.approx(-1 / 3)
    assert out["magnitude_romano"] == "medium"


def test_cliffs_delta_is_antisymmetric_and_saturates_on_complete_dominance():
    rng = np.random.default_rng(29)
    x, y = rng.normal(0, 1, 60), rng.normal(0.7, 1, 70)
    assert S.cliffs_delta(x, y)["delta"] == pytest.approx(
        -S.cliffs_delta(y, x)["delta"])
    assert S.cliffs_delta([10, 11], [1, 2, 3])["delta"] == pytest.approx(1.0)
    assert S.cliffs_delta([1, 2], [1, 2])["delta"] == pytest.approx(0.0)


def test_cohens_d_publishes_d_pooled_and_keeps_d_z_for_the_supplement():
    """a = 1..5 (mean 3, var 2.5), b = 2..6 (mean 4, var 2.5).
       pooled sd = sqrt((4*2.5 + 4*2.5)/8) = sqrt(2.5) = 1.5811 -> d = -0.6325.
       paired differences are all exactly -1 with sd 0 -> d_z undefined (nan).

    design 7.4 revision 5: `d` must be `d_pooled`, there must be no switch promoting
    `d_z`, and the withdrawn #39 comparability justification must be recorded.
    """
    out = S.cohens_d([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
    assert out["pooled_sd"] == pytest.approx(np.sqrt(2.5))
    assert out["d_pooled"] == pytest.approx(-1 / np.sqrt(2.5), rel=1e-9)
    assert out["d"] == out["d_pooled"]
    assert np.isnan(out["d_z_paired"])
    assert out["published_convention"] == "d_pooled"
    assert "qualitative" in out["ref39_note"]
    # d_z is computed, but only as a supplementary number
    out2 = S.cohens_d([1, 2, 3, 4, 5], [2, 4, 4, 5, 9])
    diff = np.array([1 - 2, 2 - 4, 3 - 4, 4 - 5, 5 - 9], dtype=float)
    assert out2["d_z_paired"] == pytest.approx(diff.mean() / diff.std(ddof=1))
    assert out2["d"] == out2["d_pooled"] != out2["d_z_paired"]
    # the API offers no way to publish d_z: there is no `paired` switch any more
    import inspect
    assert "paired" not in inspect.signature(S.cohens_d).parameters


def test_d_z_is_the_larger_of_the_two_for_positively_correlated_folds():
    """design 7.4's stated reason for publishing d_pooled: it is the more conservative
    of the two, because d_z is inflated by the pairing. Verified, not assumed."""
    a = np.array([0.30, 0.34, 0.28, 0.36, 0.32])
    b = np.array([0.36, 0.39, 0.35, 0.40, 0.38])   # strongly correlated with a
    assert np.corrcoef(a, b)[0, 1] > 0.9
    out = S.cohens_d(a, b)
    assert abs(out["d_z_paired"]) > abs(out["d_pooled"])
    assert out["d"] == out["d_pooled"]             # the conservative one is published


def test_r_ci_retention_hand_computed_and_refuses_a_chance_level_denominator():
    """design 7.4: R_CI = (CI - 0.5)/(CI_rand - 0.5). (0.6-0.5)/(0.8-0.5) = 1/3."""
    assert S.retention_r_ci(0.6, 0.8)["r_ci"] == pytest.approx(1 / 3)
    assert S.retention_r_ci(0.9, 0.9)["r_ci"] == pytest.approx(1.0)
    bad = S.retention_r_ci(0.55, 0.5)
    assert np.isnan(bad["r_ci"]) and "chance level" in bad["reason"]
    worse = S.retention_r_ci(0.52, 0.48)
    assert np.isnan(worse["r_ci"]) and worse["reason"]


def test_control_gap_sign_means_what_design_7_4_says():
    """`G >= 0` means the model is NOT beating a shortcut."""
    beaten = S.control_gap(0.50, [0.45, 0.60])
    assert beaten["control_gap"] == pytest.approx(0.05)
    assert beaten["model_beats_all_controls"] is False
    better = S.control_gap(0.40, [0.45, 0.60])
    assert better["model_beats_all_controls"] is True


# ============================================================== the T_E gate (8.4.2)
def _three_arms(rng, n_units=20, per=12, cold_shift=0.0, unit_noise=0.0):
    units = np.repeat([f"d{i}" for i in range(n_units)], per)
    n = n_units * per
    y = rng.uniform(5, 10, n)
    f_full = y + rng.normal(0, 0.3, n)
    f_warm = y + rng.normal(0, 0.3, n)
    off = np.repeat(rng.normal(0, unit_noise, n_units), per) if unit_noise else 0.0
    f_cold = y + rng.normal(0, 0.3, n) + cold_shift + off
    return y, f_cold, f_warm, f_full, units


def test_t_e_gate_FAILS_when_the_interval_contains_zero():
    """design 8.4.2 condition 3, the direction that matters.

    The three arms are statistically indistinguishable here, so T_E's interval must
    straddle 0 and the gate must refuse nu_share. A gate that only ever returned True
    would pass the opposite test but fail this one.
    """
    rng = np.random.default_rng(31)
    y, fc, fw, ff, units = _three_arms(rng, cold_shift=0.0)
    out = S.a5_fold_inference(y, fc, fw, ff, units, n_resamples=400, seed=3)
    gate = out["t_e_gate"]
    assert gate["ci_low"] < 0 < gate["ci_high"]
    assert gate["passes"] is False
    assert "CONTAINS 0" in gate["reason"] and "suppressed" in gate["reason"]
    assert gate["condition"] == "design 8.4.2 condition 3"
    # and the share must not be obtainable through the convenience wrapper either
    share = S.nu_share_interval(y, fc, fw, ff, units, n_resamples=200, seed=3)
    assert share["available"] is False and "suppressed" in share["reason"]


def test_t_e_gate_passes_only_for_a_gap_its_own_interval_separates_from_zero():
    rng = np.random.default_rng(37)
    y, fc, fw, ff, units = _three_arms(rng, cold_shift=1.5)
    out = S.a5_fold_inference(y, fc, fw, ff, units, n_resamples=400, seed=3)
    gate = out["t_e_gate"]
    assert out["T_E"].estimate > 0
    assert gate["ci_low"] > 0 and gate["passes"] is True
    assert "excludes 0" in gate["reason"]
    share = S.nu_share_interval(y, fc, fw, ff, units, n_resamples=300, seed=3)
    assert share["available"] is True
    assert np.isfinite(share["result"].estimate)


def test_t_e_gate_refuses_a_gap_that_is_only_significant_if_pairs_are_treated_as_independent():
    """The clustered case design 7.1 is built for: the COLD arm's bias is constant within
    a drug and averages out across only 8 drugs. Treating 96 pairs as independent makes
    the gap look real; resampling drugs shows it is not. The gate must follow the drug
    unit."""
    rng = np.random.default_rng(41)
    n_units, per = 8, 12
    units = np.repeat([f"d{i}" for i in range(n_units)], per)
    y = rng.uniform(5, 10, n_units * per)
    # per-drug squared-error excess of the COLD arm: mean +0.3, between-drug sd 0.90.
    # Over 8 drugs that is ~0.9 standard errors from 0; over 96 pairs treated as
    # independent it is ~3.5 standard errors from 0.
    d = np.array([1.6, -0.8, 1.2, -0.4, 0.8, 0.0, -0.7, 0.7])
    assert d.mean() == pytest.approx(0.3)
    f_full = y + 2.0                                     # MSE_full = 4 exactly
    f_warm = y + 2.0
    f_cold = y + np.repeat(np.sqrt(4.0 + d), per)        # MSE_cold = 4 + mean(d)
    by_drug = S.a5_fold_inference(y, f_cold, f_warm, f_full, units,
                                  n_resamples=600, seed=5)
    by_pair = S.a5_fold_inference(y, f_cold, f_warm, f_full,
                                  np.array([f"p{i}" for i in range(y.size)]),
                                  n_resamples=600, seed=5)
    assert by_drug["T_E"].estimate == pytest.approx(0.3, abs=1e-9)
    assert by_pair["t_e_gate"]["passes"] is True        # the anti-conservative answer
    assert by_drug["t_e_gate"]["passes"] is False       # the correct one
    width_drug = by_drug["T_E"].ci_high - by_drug["T_E"].ci_low
    width_pair = by_pair["T_E"].ci_high - by_pair["T_E"].ci_low
    assert width_drug > width_pair


def test_a5_identity_holds_on_the_point_estimates_AND_on_every_replicate():
    """design 8.2.2: `nu + delta = T_E` exactly.

    This is not the arithmetic tautology the auditor removed: the identity can only hold
    replicate by replicate if the three statistics are evaluated on the SAME unit
    resample. A bug that gave each statistic its own resample stream (a different seed,
    a second rng, a per-metric shuffle) would leave the point estimates intact and break
    the replicates -- which is what the second assertion detects.
    """
    rng = np.random.default_rng(43)
    y, fc, fw, ff, units = _three_arms(rng, cold_shift=0.4)
    out = S.a5_fold_inference(y, fc, fw, ff, units, n_resamples=200, seed=7,
                              keep_replicates=True)
    assert out["identity_residual_point"] < 1e-12
    assert out["identity_residual_max_replicate"] < 1e-12
    reps = {k: out[k].replicates for k in ("T_E", "nu", "delta")}
    assert all(v is not None and v.size > 100 for v in reps.values())
    assert np.max(np.abs(reps["nu"] + reps["delta"] - reps["T_E"])) < 1e-12
    # the replicate clouds must differ from each other: identical arrays would mean the
    # three statistics were not actually different functions
    assert np.std(reps["nu"]) > 0 and not np.array_equal(reps["nu"], reps["T_E"])


def test_a5_inference_refuses_arms_scored_on_different_pairs():
    rng = np.random.default_rng(47)
    y, fc, fw, ff, units = _three_arms(rng)
    with pytest.raises(ValueError):
        S.a5_fold_inference(y, fc[:-1], fw, ff, units, n_resamples=10)


# ======================================================================= RQ5 stability
def _tau_input(order):
    """mean MSE for the 7 pinned settings, in the given rank order (best first)."""
    return {s: 0.10 * (i + 1) for i, s in enumerate(order)}


def test_rank_stability_detects_a_perfect_reversal_and_a_perfect_agreement():
    """7 pinned settings, lower MSE is better. A reversed ordering must give tau_b = -1
    and all 21 pairwise reversals; an identical ordering tau_b = +1 and none."""
    order = list(S.TAU_SETTINGS)
    base = _tau_input(order)
    rev = _tau_input(order[::-1])
    out = S.rank_stability({"random": base, "colddrug": rev, "coldtarget": dict(base)})
    assert out["settings"] == list(S.TAU_SETTINGS)
    pairs = {(p["regime_a"], p["regime_b"]): p for p in out["pairs"]}
    rr = pairs[("random", "colddrug")]
    assert rr["kendall_tau_b"] == pytest.approx(-1.0)
    assert rr["n_reversals"] == 21 == rr["n_comparable_setting_pairs"]
    assert rr["n_settings"] == 7
    ok = pairs[("random", "coldtarget")]
    assert ok["kendall_tau_b"] == pytest.approx(1.0) and ok["n_reversals"] == 0
    assert all(p["is_primary"] is False for p in out["pairs"])


def test_rank_stability_counts_a_single_adjacent_swap_correctly():
    order = list(S.TAU_SETTINGS)
    a = _tau_input(order)
    swapped = order[:2] + [order[3], order[2]] + order[4:]
    b = _tau_input(swapped)
    out = S.rank_stability({"r1": a, "r2": b})
    p = out["pairs"][0]
    assert p["n_reversals"] == 1
    assert p["kendall_tau_b"] == pytest.approx(1 - 2 * 1 / 21)   # (21-2*1)/21


def test_rank_stability_refuses_z1_and_z2_and_refuses_a_subset():
    """design 7.5 revision 5b: Z1's position is fixed by construction so including it
    inflates tau, and Z2 does not train. The set may also not be trimmed after the runs.
    """
    full = _tau_input(list(S.TAU_SETTINGS))
    with_z1 = dict(full, Z1_constant=0.80)
    with pytest.raises(ValueError):
        S.rank_stability({"random": with_z1, "colddrug": with_z1})
    with pytest.raises(ValueError):
        S.rank_stability({"random": dict(full, Z2_nn_copy=0.5),
                          "colddrug": dict(full, Z2_nn_copy=0.5)})
    short = {k: v for k, v in full.items() if k != "C3_target_only"}
    with pytest.raises(ValueError):
        S.rank_stability({"random": short, "colddrug": short})
    # and the honest input still works
    assert S.rank_stability({"random": full, "colddrug": full})["pairs"][0][
        "kendall_tau_b"] == pytest.approx(1.0)
    assert S.TAU_EXCLUDED == ("Z1_constant", "Z2_nn_copy")


def test_rank_stability_bootstrap_gives_an_interval_that_brackets_the_observed_tau():
    rng = np.random.default_rng(53)
    regimes = {}
    units = {}
    for reg, spread in (("random", 0.2), ("colddrug", 0.6)):
        n_units, per = 15, 8
        units[reg] = np.repeat([f"u{i}" for i in range(n_units)], per)
        y = rng.uniform(5, 10, n_units * per)
        regimes[reg] = {s: (y, y + rng.normal(0, spread * (1 + j), y.size))
                        for j, s in enumerate(S.TAU_SETTINGS)}
    out = S.rank_stability_bootstrap(regimes, units, n_resamples=120, seed=2)
    p = out["pairs"][0]
    assert p["n_valid_resamples"] > 50
    assert p["ci_low"] <= p["kendall_tau_b"] <= p["ci_high"]
    assert p["ci_low"] >= -1.0 and p["ci_high"] <= 1.0
    assert "percentile" in p["ci_method"]


# ============================================================ I/O and the csv contract
def _write_synthetic_run(tmp_path, name, y, f, drugs, targets, pair_ids,
                         with_val_row=True):
    """A deliberately SYNTHETIC predictions.parquet, named so it can never be mistaken
    for a run of the real grid."""
    import polars as pl

    d = tmp_path / f"SYNTHETIC_{name}"
    d.mkdir(parents=True, exist_ok=True)
    # audit A3-C1: the real predictions.parquet carries the GROUPING entity, because
    # that is the resampling unit of design 7.1 step 2. The synthetic fixture mirrors
    # the production schema; here the ids and the groups coincide, which is the case
    # for davis|colddrug and kiba|coldtarget on the real data too.
    rows = {"split": ["test"] * len(y), "pair_id": list(pair_ids),
            "drug_id": list(drugs), "target_id": list(targets),
            "drug_group": list(drugs), "target_group": list(targets),
            "y": [float(v) for v in y], "y_pred": [float(v) for v in f],
            "is_censored": [False] * len(y)}
    df = pl.DataFrame(rows, schema_overrides={"y": pl.Float64, "y_pred": pl.Float64,
                                              "pair_id": pl.Int64})
    if with_val_row:
        extra = df.head(1).with_columns(
            pl.lit("val").alias("split"),
            pl.lit(-999, dtype=pl.Int64).alias("pair_id"))
        df = pl.concat([df, extra])
    df.write_parquet(d / "predictions.parquet")
    return d


def test_load_predictions_filters_the_split_and_keeps_float64(tmp_path):
    d = _write_synthetic_run(tmp_path, "A", [5.0, 6.0, 7.0], [5.1, 6.2, 6.9],
                             ["d1", "d1", "d2"], ["t1", "t2", "t1"], [0, 1, 2])
    df = S.load_predictions(d, split="test")
    assert df.height == 3                      # the val row is excluded
    assert -999 not in df["pair_id"].to_list()
    assert str(df.schema["y"]) == "Float64"
    with pytest.raises(ValueError):
        S.load_predictions(d, split="train")   # no such rows -> explicit failure
    with pytest.raises(FileNotFoundError):
        S.load_predictions(tmp_path / "SYNTHETIC_nope")


def test_compare_from_runs_pairs_on_pair_id_and_picks_the_unit_from_the_regime(tmp_path):
    rng = np.random.default_rng(59)
    n = 60
    pair_ids = list(range(n))
    drugs = [f"d{i % 6}" for i in range(n)]
    targets = [f"t{i % 10}" for i in range(n)]
    y = rng.uniform(5, 10, n)
    a = _write_synthetic_run(tmp_path, "colddrug_A", y, y + 0.1, drugs, targets, pair_ids)
    b = _write_synthetic_run(tmp_path, "colddrug_B", y, y + 0.3, drugs, targets, pair_ids)
    out = S.compare_from_runs([a], [b], regime="colddrug", metrics=("mse",),
                              n_resamples=100, seed=1)
    r = out["results"]["mse"]
    assert out["pairing"]["unit"] == "drug"
    assert r.n_units == 6                       # drugs, not 60 pairs
    assert r.estimate == pytest.approx(0.01 - 0.09, abs=1e-12)
    assert S.unit_for_regime("coldtarget") == "target"
    with pytest.raises(ValueError):
        S.unit_for_regime("a5-C3")              # unknown regime is refused, not guessed


def test_compare_from_runs_refuses_sides_that_cover_different_pairs(tmp_path):
    y = np.array([5.0, 6.0, 7.0])
    a = _write_synthetic_run(tmp_path, "mismatch_A", y, y, ["d1"] * 3, ["t1"] * 3,
                             [0, 1, 2])
    b = _write_synthetic_run(tmp_path, "mismatch_B", y[:2], y[:2], ["d1"] * 2,
                             ["t1"] * 2, [0, 1])
    with pytest.raises(ValueError):
        S.compare_from_runs([a], [b], regime="colddrug", metrics=("mse",),
                            n_resamples=10)


def test_stats_csv_contract_roundtrip_and_unknown_columns_are_refused(tmp_path):
    import polars as pl

    rows = [S.stats_row(analysis="grouped_bootstrap", design_ref="design.md 7.1",
                        dataset="davis", regime="colddrug", setting_a="M2_graphdta",
                        setting_b="C1b_rf_ecfp_aac", metric="mse", estimate=-0.01,
                        ci_low=-0.05, ci_high=0.02, ci_method="BCa(95%)", p_value=0.31,
                        is_primary=True, family="davis|colddrug", unit="drug",
                        n_units=46, n_pairs=6013, n_resamples=10000)]
    out = tmp_path / "SYNTHETIC_stats.csv"
    df = S.write_stats_csv(rows, out)
    assert out.is_file()
    back = pl.read_csv(out)
    assert back.columns == S.STATS_COLUMNS
    assert back["ci_method"][0] == "BCa(95%)"
    assert back.height == 1 and df.height == 1
    with pytest.raises(KeyError):
        S.stats_row(analysis="x", not_a_column=1)
    with pytest.raises(KeyError):
        S.write_stats_csv([{"analysis": "x", "nope": 2}], out)


def test_bootstrap_rows_carry_the_interval_into_the_contract(tmp_path):
    rng = np.random.default_rng(61)
    y = rng.uniform(5, 10, 100)
    units = np.repeat([f"d{i}" for i in range(10)], 10)
    res = S.paired_bootstrap(y, y + 0.1, y + 0.3, units, metrics=("mse",),
                             n_resamples=100, seed=1, unit_name="drug")
    rows = S.bootstrap_rows(res, dataset="davis", regime="colddrug",
                            setting_a="M3_mlp", setting_b="C1b_rf_ecfp_aac",
                            family="davis|colddrug")
    assert len(rows) == 1
    r = rows[0]
    assert r["metric"] == "mse" and r["is_primary"] is True
    assert r["estimate"] == pytest.approx(-0.08, abs=1e-12)
    assert r["unit"] == "drug" and r["n_units"] == 10
    assert set(r) == set(S.STATS_COLUMNS)
    assert S.stats_csv_contract()["columns"] == S.STATS_COLUMNS


def test_the_output_path_is_always_explicit_and_results_stays_untouched(tmp_path):
    """System rule 2 / the task's rule: synthetic data may never write into `results/`.

    Behavioural, not a grep: a row is actually written, the file is checked to land in
    the tmp directory, and the repository's real results directory is checked both
    before and after the call. The signature assertion is the guard that no future edit
    can give `path` a default pointing at `results/`.

    Until the grid had run, this test asserted that `results/stats.csv` does not exist.
    The real grid has now run and the analysis stage has legitimately produced that file
    from real runs, so the premise is obsolete while the invariant it protected is not:
    what must hold is that a synthetic call leaves `results/` BYTE-FOR-BYTE UNCHANGED and
    adds no new file there. That is asserted directly below, so the test still fails if
    `write_stats_csv` ever acquires a default path into `results/` or writes there as a
    side effect -- including when the real file is absent, which is the original case.
    """
    import inspect
    from pathlib import Path as _P

    results_dir = _P(__file__).resolve().parent.parent / "results"
    real = results_dir / "stats.csv"
    before_bytes = real.read_bytes() if real.exists() else None
    before_names = sorted(p.name for p in results_dir.glob("stats*.csv"))

    sig = inspect.signature(S.write_stats_csv)
    assert sig.parameters["path"].default is inspect.Parameter.empty

    out = tmp_path / "SYNTHETIC_elsewhere" / "stats.csv"
    S.write_stats_csv([S.stats_row(analysis="grouped_bootstrap", metric="mse",
                                   estimate=-0.08)], out)
    assert out.is_file()

    after_bytes = real.read_bytes() if real.exists() else None
    assert after_bytes == before_bytes, (
        "a synthetic write_stats_csv call changed results/stats.csv; a statistics table "
        "must only ever come from real runs")
    # and no stray file appeared in results/
    assert sorted(p.name for p in results_dir.glob("stats*.csv")) == before_names
