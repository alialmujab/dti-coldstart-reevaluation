"""
test_noise_ceiling.py -- design.md 2.5 / 11.0 and hand-off 8b.

The gate in design 12 step 8b is that the regenerated values reproduce the table of
design 2.5.3 ("0.03223 / 0.00092") to 5 decimals. These tests assert that against the
real processed data, plus hand-computed toy cases for the two definitions.
"""

import numpy as np
import pytest

import data as datamod
import metrics as M
import noise_ceiling as NC


# ------------------------------------------------------------------ hand-computed
def test_mse_floor_hand_computed():
    """cells [A,A,B], y = [1,3,7]: y_bar_A = 2, y_bar_B = 7
    -> residuals 1, 1, 0 -> MSE_floor = (1 + 1 + 0)/3 = 2/3."""
    y = [1.0, 3.0, 7.0]
    cells = ["A", "A", "B"]
    out = M.mse_floor(y, cells)
    assert out["mse_floor"] == pytest.approx(2.0 / 3.0)
    assert out["n_cells"] == 2 and out["n_cells_multi"] == 1
    assert out["n_pairs_in_multi_cells"] == 2
    # restricted to the multi-measurement cell: (1 + 1)/2 = 1
    assert out["mse_floor_multi_cells_only"] == pytest.approx(1.0)


def test_mse_floor_is_zero_without_duplicate_inputs():
    assert M.mse_floor([1.0, 2.0, 3.0], ["A", "B", "C"])["mse_floor"] == pytest.approx(0.0)


def test_mse_floor_with_external_cell_means():
    """design 2.5.2: for the random split the floor is also computed with cell means
    from the whole dataset; here the mean of cell A is forced to 0."""
    out = M.mse_floor([1.0, 3.0], ["A", "A"], ref_means={"A": 0.0})
    assert out["mse_floor"] == pytest.approx((1.0 + 9.0) / 2)
    assert out["means_from"] == "whole_dataset"


def test_ci_ceiling_hand_computed():
    """y = [1,2,3], cells = [A,A,B]: Z = 3 comparable pairs, of which exactly one
    ((0,1)) lives inside a cell -> ceiling = 1 - 0.5 * 1/3."""
    out = M.ci_ceiling([1.0, 2.0, 3.0], ["A", "A", "B"])
    assert out["Z"] == 3 and out["n_comparable_pairs_within_cells"] == 1
    assert out["ci_ceiling"] == pytest.approx(1.0 - 0.5 / 3.0)


def test_ci_ceiling_is_one_without_duplicate_inputs():
    out = M.ci_ceiling([1.0, 2.0, 3.0], ["A", "B", "C"])
    assert out["ci_ceiling"] == pytest.approx(1.0)


def test_reference_levels_has_both_mandatory_columns():
    """design 11.0: every MSE is printed next to the constant-predictor MSE of the
    same evaluation set AND the noise floor."""
    y = np.array([5.0, 5.0, 6.0, 7.0])
    ref = M.reference_levels(y, ["A", "A", "B", "C"], y_train=np.array([5.0, 6.0]))
    assert ref["const_predictor_train_mean"] == pytest.approx(5.5)
    assert ref["const_predictor_mse"] == pytest.approx(np.mean((y - 5.5) ** 2))
    assert ref["const_predictor_best_mse"] == pytest.approx(float(np.var(y)))
    assert ref["noise_floor"]["mse_floor"] == pytest.approx(0.0)
    assert ref["ci_ceiling"]["ci_ceiling"] <= 1.0


# ------------------------------------------------- the measured values of design 2.5.3
@pytest.fixture(scope="module")
def measured():
    return {ds: NC.dataset_level(datamod.load_bundle(ds)) for ds in ("davis", "kiba")}


def test_davis_values_reproduce_design_2_5_3(measured):
    d = measured["davis"]
    assert d["n_pairs"] == 30056
    assert d["n_cells"] == 25772                      # == #39's deduplicated Davis
    assert d["n_cells_multi_measurement"] == 1224
    assert d["n_cells_conflicting"] == 546
    assert d["max_spread_within_cell"] == pytest.approx(4.745, abs=5e-4)
    assert d["n_pairs_in_multi_cells"] == 5508
    assert d["pct_pairs_in_multi_cells"] == pytest.approx(18.33, abs=0.01)
    assert d["mse_floor_all_pairs"] == pytest.approx(0.03223, abs=5e-6)
    assert d["mse_floor_multi_cells_only"] == pytest.approx(0.1759, abs=5e-5)
    assert d["floor_pct_of_const_predictor"] == pytest.approx(4.03, abs=0.01)
    assert d["const_predictor_mse_all_pairs"] == pytest.approx(0.8005, abs=5e-5)


def test_kiba_values_reproduce_design_2_5_3(measured):
    k = measured["kiba"]
    assert k["n_pairs"] == 118254
    assert k["n_cells"] == 117657
    assert k["n_cells_multi_measurement"] == 473
    assert k["n_cells_conflicting"] == 288
    assert k["max_spread_within_cell"] == pytest.approx(2.778, abs=5e-4)
    assert k["n_pairs_in_multi_cells"] == 1070
    assert k["pct_pairs_in_multi_cells"] == pytest.approx(0.90, abs=0.01)
    assert k["mse_floor_all_pairs"] == pytest.approx(0.00092, abs=5e-6)
    assert k["mse_floor_multi_cells_only"] == pytest.approx(0.1020, abs=5e-5)
    assert k["floor_pct_of_const_predictor"] == pytest.approx(0.13, abs=0.01)
    assert k["const_predictor_mse_all_pairs"] == pytest.approx(0.7005, abs=5e-5)
    # design 2.3 item 3 quotes 0.151 as the median spread; that is the median over ALL
    # multi-measurement cells, not over the conflicting subset (0.410)
    assert k["median_spread_multi_cells"] == pytest.approx(0.151, abs=5e-4)
    assert k["median_spread_conflicting_cells"] == pytest.approx(0.410, abs=5e-4)


def test_davis_noncensored_floor_is_the_within_subset_bound(measured):
    """design 2.5.2/2.5.3/11.0 (revision 3, item D2): the published ceiling for the
    Davis non-censored subset is **0.07124**, computed with y_bar_c inside the
    evaluated subset. 0.08413 is `MSE_floor^(full-opt)`, a reference that is NOT a
    bound and must never be called irreducible.

    This test is written against the specification, so it FAILS if anyone restores the
    superseded reading under the canonical key.
    """
    nc = measured["davis"]["noncensored"]
    assert nc["n_pairs"] == 9125
    assert nc["mse_floor"] == pytest.approx(0.07124, abs=5e-6)
    assert nc["mse_floor_full_opt"] == pytest.approx(0.08413, abs=5e-6)
    # the direction revision 3 proves: the full-opt quantity can only be larger
    assert nc["mse_floor"] <= nc["mse_floor_full_opt"]
    assert nc["published_bound"].startswith("mse_floor")
    assert "not a lower" in nc["note"].lower() or "NOT a lower" in nc["note"]
    assert "never be called irreducible" in nc["note"]
    assert "which_matches_design_2_5_3" not in nc
    assert nc["const_predictor_mse"] == pytest.approx(1.0963, abs=5e-5)


def test_full_opt_is_never_below_the_bound_on_random_folds(measured):
    """The same inequality, exercised through the per-fold path: on the random folds
    cells straddle the boundary, so the two readings differ and the whole-dataset one
    is the larger."""
    b = datamod.load_bundle("davis")
    log = __import__("utils").get_logger("test.nc2")
    rows = [r for r in NC.per_fold(b, ["random"], None, log)]
    for r in rows:
        assert r["mse_floor_cellmeans_from_whole_dataset"] >= r["mse_floor"]
        assert r["duplicate_input_leakage_term"] == pytest.approx(
            r["mse_floor_cellmeans_from_whole_dataset"] - r["mse_floor"], abs=1e-12)


def test_floor_versus_published_davis_mse_is_a_diagnostic_not_a_gate(measured):
    """audit m2: the comparison of design 2.5.3 item 1 uses literature MSEs that are
    THIRD-PARTY TRANSCRIPTIONS (HiF-DTA restating GraphDTA/DeepDTA) and that § 11.3
    item 2 still requires `citation-verifier` to read from Oztuerk et al. Table 2/3
    and Nguyen et al. Table 2. A pending number must not be load-bearing, so this is
    reported, not asserted."""
    floor = measured["davis"]["mse_floor_all_pairs"]
    ratios = {"vs_HiF-DTA_0.1654_UNVERIFIED": floor / 0.1654,
              "vs_DeepDTA_0.261_UNVERIFIED": floor / 0.261}
    print("diagnostic (not a gate), pending citation-verifier:", ratios)
    assert floor > 0            # the only thing this test is allowed to enforce


def test_per_fold_floors_exist_and_are_bounded(measured):
    b = datamod.load_bundle("davis")
    log = __import__("utils").get_logger("test.nc")
    rows = NC.per_fold(b, ["random", "colddrug", "coldtarget"], None, log)
    assert len(rows) == 15
    for r in rows:
        assert 0.0 <= r["mse_floor"] <= measured["davis"]["const_predictor_mse_all_pairs"]
        assert 0.0 < r["ci_ceiling"] <= 1.0
        if r["regime"] == "random":
            # a cell CAN straddle a random split, so the two readings differ and the
            # difference is the duplicate-input leakage term (design 2.5.2)
            assert r["duplicate_input_leakage_term"] > 0.0
        else:
            assert "duplicate_input_leakage_term" not in r
