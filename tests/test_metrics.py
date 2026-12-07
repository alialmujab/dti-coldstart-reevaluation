"""
test_metrics.py -- design.md gate for hand-off 4: "metrics.py unit-tested against
hand-computed CI / Pearson / Spearman on a small toy set".

Every CI expectation below is computed BY HAND from the pinned definition of
design.md 1.3 (ties in the label excluded from Z; tied predictions score 0.5), with
the derivation written out in the test, because the tie policy is exactly where
cross-paper CI comparisons silently break.
"""

import numpy as np
import pytest
from scipy import stats

import metrics as M


def test_ci_perfect_ranking():
    # 3 comparable pairs, all concordant -> CI = 3/3
    assert M.concordance_index([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_ci_reversed_ranking():
    # 3 comparable pairs, all discordant -> CI = 0/3
    assert M.concordance_index([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(0.0)


def test_tied_labels_are_excluded_from_Z():
    """y = [1,1,2]: the (0,1) pair has y_i == y_j and must NOT enter Z."""
    y = [1.0, 1.0, 2.0]
    f = [5.0, 0.0, 9.0]
    c = M.ci_components(y, f)
    assert c["n_pairs_total"] == 3          # 3 choose 2
    assert c["n_pairs_tied_label"] == 1     # the (0,1) pair
    assert c["Z"] == 2
    assert c["concordant"] == 2 and c["discordant"] == 0 and c["tied_pred"] == 0
    assert M.concordance_index(y, f) == pytest.approx(1.0)


def test_tied_prediction_scores_one_half():
    """One comparable pair with equal predictions -> zeta(0) = 0.5."""
    assert M.concordance_index([1.0, 2.0], [5.0, 5.0]) == pytest.approx(0.5)


def test_constant_prediction_gives_ci_one_half():
    """A constant predictor ties every pair -> CI = 0.5 exactly (the chance level
    design 7.4 normalises R_CI against)."""
    y = np.array([5.0, 5.0, 6.0, 7.0, 9.0])
    f = np.full(5, 5.4)
    assert M.concordance_index(y, f) == pytest.approx(0.5)


def test_ci_hand_computed_mixed_case():
    """y = [5,5,5,6,7], f = [1,2,3,0,4]  (a miniature Davis: a censored mass at 5).

    Hand derivation:
      total pairs            = 10
      tied-label pairs       = 3   (the three pairs among the three 5s)  -> excluded
      Z                      = 7
      (5,6) pairs: (0,3),(1,3),(2,3): y=6 > 5 but f=0 < 1,2,3            -> 3 discordant
      (5,7) pairs: (0,4),(1,4),(2,4): y=7 > 5 and f=4 > 1,2,3            -> 3 concordant
      (6,7) pair : (3,4)            : y=7 > 6 and f=4 > 0                -> 1 concordant
      CI = (4 + 0.5*0) / 7 = 4/7
    """
    y = [5.0, 5.0, 5.0, 6.0, 7.0]
    f = [1.0, 2.0, 3.0, 0.0, 4.0]
    c = M.ci_components(y, f)
    assert (c["Z"], c["concordant"], c["discordant"], c["tied_pred"]) == (7, 4, 3, 0)
    assert M.concordance_index(y, f) == pytest.approx(4.0 / 7.0)


def test_ci_hand_computed_with_both_tie_kinds():
    """y = [1,1,2,3], f = [7,7,7,2].

      pairs: 6 total; tied-label: (0,1) -> Z = 5
      (0,2): y2>y1? y=2>1, f 7 vs 7 -> tied prediction   -> 0.5
      (1,2): same                                        -> 0.5
      (0,3): y=3>1, f 2 < 7                              -> discordant
      (1,3): same                                        -> discordant
      (2,3): y=3>2, f 2 < 7                              -> discordant
      CI = (0 + 0.5*2) / 5 = 0.2
    """
    y = [1.0, 1.0, 2.0, 3.0]
    f = [7.0, 7.0, 7.0, 2.0]
    c = M.ci_components(y, f)
    assert (c["Z"], c["concordant"], c["discordant"], c["tied_pred"]) == (5, 0, 3, 2)
    assert M.concordance_index(y, f) == pytest.approx(0.2)


def test_ci_is_nan_when_no_comparable_pair_exists():
    assert np.isnan(M.concordance_index([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_fast_ci_equals_bruteforce_on_random_data_with_many_ties(seed):
    """design 1.3: the O(n log n) implementation must equal the O(n^2) reference."""
    rng = np.random.default_rng(seed)
    n = 400
    # 60 % of the labels pinned to one value, predictions rounded to create ties
    y = np.where(rng.random(n) < 0.6, 5.0, rng.uniform(5, 11, n))
    f = np.round(rng.uniform(4, 11, n), 1)
    assert M.concordance_index(y, f) == pytest.approx(
        M.concordance_index_bruteforce(y, f), abs=1e-12
    )


def test_validate_ci_implementation_reports_agreement():
    rng = np.random.default_rng(7)
    y = np.where(rng.random(3000) < 0.7, 5.0, rng.uniform(5, 11, 3000))
    f = rng.uniform(4, 11, 3000)
    rep = M.validate_ci_implementation(y, f, n_sub=2000, seed=4242)
    assert rep["agree"] and rep["subsample_size"] == 2000
    assert rep["abs_difference"] == pytest.approx(0.0, abs=1e-12)


def test_ci_global_not_per_target():
    """design 1.3 consequence 3: CI is global. Two targets whose within-target
    rankings are perfect can still have a global CI below 1."""
    y = np.array([5.0, 6.0, 7.0, 8.0])
    tgt = np.array(["T1", "T1", "T2", "T2"])
    f = np.array([0.0, 1.0, -5.0, -4.0])      # perfect within each target
    per = M.grouped_breakdown(y, f, tgt, min_n=2)
    assert all(v["ci"] == pytest.approx(1.0) for v in per["per_group"].values())
    assert M.concordance_index(y, f) < 1.0


def test_pearson_and_spearman_against_scipy_and_by_hand():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    f = np.array([2.0, 4.0, 6.0, 9.0])
    out = M.regression_metrics(y, f)
    assert out["pearson"] == pytest.approx(float(stats.pearsonr(y, f)[0]))
    assert out["spearman"] == pytest.approx(1.0)        # monotone -> rho = 1
    assert out["kendall_tau_b"] == pytest.approx(1.0)
    # MSE by hand: ((1)^2 + (2)^2 + (3)^2 + (5)^2) / 4 = 39/4
    assert out["mse"] == pytest.approx(39.0 / 4.0)
    assert out["rmse"] == pytest.approx(np.sqrt(39.0 / 4.0))
    assert out["mae"] == pytest.approx((1 + 2 + 3 + 5) / 4)


def test_spearman_uses_average_ranks_for_ties():
    y = np.array([1.0, 2.0, 2.0, 4.0])
    f = np.array([1.0, 3.0, 2.0, 4.0])
    assert M.regression_metrics(y, f)["spearman"] == pytest.approx(
        float(stats.spearmanr(y, f)[0])
    )


def test_kendall_tau_b_matches_scipy_variant_b():
    rng = np.random.default_rng(11)
    y = np.round(rng.uniform(5, 10, 200), 1)
    f = np.round(rng.uniform(5, 10, 200), 1)
    assert M.regression_metrics(y, f)["kendall_tau_b"] == pytest.approx(
        float(stats.kendalltau(y, f, variant="b")[0])
    )


def test_rm2_is_one_for_a_perfect_fit():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = M.rm2(y, y.copy())
    assert out["r2"] == pytest.approx(1.0)
    assert out["k"] == pytest.approx(1.0)
    assert out["rm2"] == pytest.approx(1.0)


def test_rm2_drops_when_the_prediction_is_offset():
    """r_m^2 penalises a prediction that correlates perfectly but is not on the
    identity line through the origin: r^2 = 1 while r_0^2 < 1.

    Note the complementary property, which the formula implies and which this test
    pins down below: a pure SCALE error is NOT penalised, because k is fitted.
    """
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    f = y + 2.0                      # perfect correlation, shifted
    out = M.rm2(y, f)
    assert out["r2"] == pytest.approx(1.0)
    assert out["r0_2"] < 1.0
    assert out["rm2"] < 0.9
    # and the scale-invariance that follows from fitting k:
    assert M.rm2(y, 3.0 * y)["rm2"] == pytest.approx(1.0)


def test_noncensored_block_is_reported_separately():
    """design 1.5 / A6: Davis metrics restricted to the pKd > 5 mass."""
    y = np.array([5.0, 5.0, 6.0, 7.0])
    f = np.array([5.1, 5.2, 6.5, 6.6])
    cens = np.array([True, True, False, False])
    out = M.all_metrics(y, f, is_censored=cens, breakdowns=False)
    assert out["noncensored"]["n"] == 2
    assert out["censored_only"]["n"] == 2
    assert out["noncensored"]["mse"] == pytest.approx(((0.5) ** 2 + (0.4) ** 2) / 2)
    assert out["global"]["n"] == 4
