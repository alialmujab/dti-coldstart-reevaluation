"""
test_a5.py -- design.md 8.2 (revision 2) and 8.5: the three-arm confound control.

Checks, against the manifests actually written by `a5_control.py --build`:
  * all 16+ `matching` flags of design 8.5.3 are true on all 12 fold-cells
  * E(k) is the intersection of the cold and random test blocks, is never trained on
    by any arm, and is >= eval_pairs_min
  * COLD and WARM are matched exactly on training-pair count, distinct grouping
    entities and other-side coverage, and share V(k) and E(k)
  * WARM contains every evaluated entity, COLD contains none
  * the decomposition nu + delta = T_E is an exact identity (arithmetic check on
    synthetic predictions over one shared evaluation set)
  * the superseded `*_ctrl-C*` manifests are refused by the loader (design 8.5.4)
  * no matching parameter is hard-coded: configs/a5.json carries all design 8.5.2 keys
"""

import json

import numpy as np
import pytest

import a5_control as A5
import data as datamod
from utils import repo_path

DATASETS = ["davis", "kiba"]
CONTROLS = ["C1", "C2"]
DESIGN_KEYS = [
    "master_seed", "n_folds", "controls", "parent_random_manifest", "eval_set_source",
    "eval_pairs_max", "eval_pairs_min", "val_set", "match_distinct_entities",
    "match_other_side_coverage", "match_train_pairs", "cold_arm_reuse_tolerance_frac",
    "warm_seen_fraction", "filler_selection", "settings", "stratify_subsample_on",
    "tolerance_pp", "assert_identity",
]
FLAGS = [
    "PAIR_COUNT_MATCH_COLD_WARM_EXACT", "ENTITY_COUNT_MATCH_COLD_WARM_EXACT",
    "OTHER_SIDE_COVERAGE_MATCH_EXACT", "VAL_SET_IDENTICAL", "EVAL_SET_IDENTICAL",
    "EVAL_DISJOINT_FROM_COLD_TRAIN", "EVAL_DISJOINT_FROM_WARM_TRAIN",
    "EVAL_DISJOINT_FROM_FULL_TRAIN", "EVAL_SUBSET_OF_PARENT_COLD_TEST",
    "EVAL_SUBSET_OF_RANDOM_TEST", "WARM_CONTAINS_ALL_EVALUATED_ENTITIES",
    "COLD_CONTAINS_NO_EVALUATED_ENTITY", "ALL_CHECKS_PASS",
]


@pytest.fixture(scope="module")
def a5cfg():
    return A5.load_a5_config()


def test_config_file_carries_every_design_8_5_2_key(a5cfg):
    for k in DESIGN_KEYS:
        assert k in a5cfg, k
    assert a5cfg["match_train_pairs"] in ("subsample_both_arms",
                                          "exact_by_extra_entities", "report_deficit")
    assert a5cfg["match_train_pairs"] == "subsample_both_arms", \
        "the recommended default of design 8.5.2"
    assert a5cfg["eval_set_source"] == "intersect_random_test"
    assert a5cfg["assert_identity"] is True


def test_config_is_the_only_source_of_matching_parameters():
    """A grep-style guard: the numeric matching constants must not appear in code."""
    src = (repo_path("") / "src" / "a5_control.py").read_text(encoding="utf-8")
    for literal in ("0.005", "eval_pairs_min = 500", "n_folds = 3", "= 1e-9"):
        assert literal not in src, f"{literal!r} is hard-coded in a5_control.py"
    # every matching decision must be read from the config dict
    for key in ("cold_arm_reuse_tolerance_frac", "match_train_pairs", "eval_pairs_min",
                "stratify_subsample_on", "identity_tolerance"):
        assert f'a5cfg["{key}"]' in src or f'a5cfg.get("{key}"' in src, key
    # 0.6857 appears only inside the SUPERSEDED_REASON message (a historical fact
    # about the old manifests), never as a parameter:
    assert src.count("0.6857") == 1 and "SUPERSEDED_REASON" in src


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("control", CONTROLS)
def test_all_matching_flags_true(ds, control, a5cfg):
    man = datamod.read_manifest(ds, f"a5-{control}")
    assert man["regime"] == "A5" and man["control"] == control
    assert man["config"]["match_train_pairs"] == a5cfg["match_train_pairs"]
    assert len(man["folds"]) == a5cfg["n_folds"]
    for f in man["folds"]:
        m = f["matching"]
        for flag in FLAGS:
            assert flag in m, flag
            assert m[flag] is True, (ds, control, f["fold"], flag)


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("control", CONTROLS)
def test_eval_set_is_the_intersection_and_never_trained_on(ds, control, a5cfg):
    regime = {"C1": "colddrug", "C2": "coldtarget"}[control]
    man = datamod.read_manifest(ds, f"a5-{control}")
    for f in man["folds"]:
        k = f["fold"]
        cold = datamod.load_fold(ds, regime, k)
        rnd = datamod.load_fold(ds, "random", k)
        E = np.asarray(f["eval_pairs"])
        assert np.array_equal(E, np.intersect1d(cold.test, rnd.test))
        assert E.size >= a5cfg["eval_pairs_min"]
        assert np.array_equal(np.asarray(f["val_pairs"]), cold.val)
        sE = set(E.tolist())
        assert not (sE & set(rnd.train.tolist()))          # FULL arm
        for arm in ("cold", "warm"):
            tp = f["arms"][arm]["train_pairs"]
            if tp is not None:
                assert not (sE & set(tp))
        assert not (sE & set(f["val_pairs"]))


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("control", CONTROLS)
def test_cold_and_warm_are_matched(ds, control):
    b = datamod.load_bundle(ds)
    man = datamod.read_manifest(ds, f"a5-{control}")
    g = b.drug_groups if control == "C1" else b.target_groups
    o = b.target_groups if control == "C1" else b.drug_groups
    regime = {"C1": "colddrug", "C2": "coldtarget"}[control]
    for f in man["folds"]:
        cold, warm = f["arms"]["cold"], f["arms"]["warm"]
        assert cold["n_train"] == warm["n_train"] == f["matched_train_pair_count"]
        assert cold["n_distinct_group_entities"] == warm["n_distinct_group_entities"]
        assert (cold["n_distinct_other_side_entities"]
                == warm["n_distinct_other_side_entities"])
        # the parent's training-entity count is what both arms must equal (8.2.3)
        parent = datamod.load_fold(ds, regime, f["fold"])
        assert cold["n_distinct_group_entities"] == np.unique(g[parent.train]).size
        wtp = np.asarray(warm["train_pairs"])
        ev_entities = set(np.unique(g[np.asarray(f["eval_pairs"])]).tolist())
        assert ev_entities <= set(np.unique(g[wtp]).tolist())
        assert len(warm["filler_entities"]) == (
            cold["n_distinct_group_entities"] - len(warm["seen_entities"]))
        assert 0.0 < warm["seen_fraction_per_entity"]["median"] <= 1.0


def test_davis_c1_feasibility_matches_the_measured_table():
    """design 8.2.4, Davis cold-drug row: |E| = 1265/1224/1319, N* = 19067/19108/19013,
    deficit 6.22/6.02/6.49 %. These three rows are forced by the complete matrix
    (every drug has degree 442) and reproduce the design table exactly."""
    man = datamod.read_manifest("davis", "a5-C1")
    want = [(1265, 19067, 6.22), (1224, 19108, 6.02), (1319, 19013, 6.49)]
    for f, (n_eval, n_star, pct) in zip(man["folds"], want):
        m = f["matching"]
        assert m["n_parent_train"] == 20332
        assert m["n_eval"] == n_eval
        assert f["matched_train_pair_count"] == n_star
        assert 100 * m["deficit_frac"] == pytest.approx(pct, abs=0.01)
        assert m["deficit_pairs"] == n_eval          # the deficit IS |E| on Davis C1
        assert f["arms"]["cold"]["source"] == "train"


def test_kiba_arms_are_free_and_exactly_matched():
    """design 8.2.4: on KIBA the degree heterogeneity gives large slack, so N* equals
    the parent count on every fold and the COLD arm is reused, i.e. free."""
    for control in CONTROLS:
        man = datamod.read_manifest("kiba", f"a5-{control}")
        for f in man["folds"]:
            m = f["matching"]
            assert m["deficit_pairs"] == 0 and m["deficit_frac"] == 0.0
            assert f["arms"]["cold"]["source"] == "reuse_main_grid"
            assert f["arms"]["cold"]["train_pairs"] is None
            assert m["warm_capacity"] > m["n_parent_train"]


def test_full_arm_is_always_reused():
    for ds in DATASETS:
        for control in CONTROLS:
            man = datamod.read_manifest(ds, f"a5-{control}")
            for f in man["folds"]:
                full = f["arms"]["full"]
                assert full["source"] == "reuse_main_grid"
                assert full["train_pairs"] is None
                assert full["main_grid_selector"]["regime"] == "random"
                assert full["main_grid_selector"]["fold"] == f["fold"]


def test_superseded_manifests_are_refused():
    """design 8.5.4: the old files stay on disk for the audit trail but no run may
    load them."""
    for ds in DATASETS:
        for legacy in ("a5-colddrug", "a5-coldtarget"):
            p = datamod.manifest_path(ds, legacy)
            obj = json.loads(p.read_text(encoding="utf-8"))
            assert obj["SUPERSEDED_BY"].startswith(f"{ds}_a5-")
            assert "8.5.4" in obj["SUPERSEDED_REASON"]
            with pytest.raises(SystemExit):
                datamod.read_manifest(ds, legacy)


def test_loader_requires_an_arm_and_refuses_reused_arms():
    with pytest.raises(ValueError):
        datamod.load_fold("davis", "a5-C1", 0)                 # no arm
    f = datamod.load_fold("davis", "a5-C1", 0, arm="warm")
    assert f.info["arm"] == "warm" and f.test.size == 1265
    assert f.train.size == 1265 + 0 or f.train.size == 19067
    with pytest.raises(SystemExit):
        datamod.load_fold("kiba", "a5-C1", 0, arm="cold")      # reuse_main_grid
    with pytest.raises(SystemExit):
        datamod.load_fold("davis", "a5-C1", 0, arm="full")     # always reused


def test_train_time_leakage_assertions_for_both_arms():
    b = datamod.load_bundle("davis")
    warm = datamod.load_fold("davis", "a5-C1", 0, arm="warm")
    rep = datamod.assert_fold_is_leak_free(b, warm)
    assert rep["all_passed"] and rep["checks"]["a5_warm_contains_all_evaluated_entities"]
    cold = datamod.load_fold("davis", "a5-C1", 0, arm="cold")
    rep = datamod.assert_fold_is_leak_free(b, cold)
    assert rep["all_passed"] and rep["checks"]["a5_cold_contains_no_evaluated_entity"]


def test_decomposition_is_an_exact_identity():
    """design 8.2.2: because all three arms are scored on the SAME pairs, the two
    differences telescope. Checked arithmetically on synthetic predictions."""
    rng = np.random.default_rng(0)
    y = rng.uniform(5, 10, 500)
    p_cold = y + rng.normal(0, 0.9, 500)
    p_warm = y + rng.normal(0, 0.5, 500)
    p_full = y + rng.normal(0, 0.3, 500)
    mse = lambda p: float(np.mean((p - y) ** 2))
    T_E = mse(p_cold) - mse(p_full)
    nu = mse(p_cold) - mse(p_warm)
    delta = mse(p_warm) - mse(p_full)
    assert abs(nu + delta - T_E) < 1e-12
    assert nu > 0 and delta > 0


def test_identity_tolerance_is_configured_not_hard_coded(a5cfg):
    assert a5cfg["identity_tolerance"] <= 1e-9
