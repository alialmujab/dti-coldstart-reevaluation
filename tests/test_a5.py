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
import metrics as M  # noqa: F401  (imported so the module is exercised on load)
from utils import repo_path

DATASETS = ["davis", "kiba"]
CONTROLS = ["C1", "C2"]
# `tolerance_pp` is deliberately absent: re-audit RM-4 established that it is not an
# A5 parameter (it belongs to design 4.2's pair-fraction balancing) and it was read
# zero times, so it was removed rather than left as an unread key.
DESIGN_KEYS = [
    "master_seed", "n_folds", "controls", "parent_random_manifest", "eval_set_source",
    "eval_pairs_max", "eval_pairs_min", "val_set",
    "match_other_side_coverage", "match_train_pairs", "cold_arm_reuse_tolerance_frac",
    "warm_seen_fraction", "filler_selection", "settings", "stratify_subsample_on",
    "assert_identity",
]
# deleted by design.md revision 4 E8 / audit RM-4; a5_control raises if they return
REMOVED_KEYS = ["tolerance_pp", "match_distinct_entities"]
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


def test_every_a5_parameter_is_actually_consulted(a5cfg):
    """audit MAJOR-4: a grep for literals cannot see a key that is never READ, and six
    keys were inert while README claimed otherwise. This test is behavioural: each
    switch must either change the built manifest or raise.
    """
    import copy

    import a5_control as A5mod

    b = datamod.load_bundle("davis")
    log = __import__("utils").get_logger("test.a5param")
    base = A5mod.build_fold(b, "C1", 0, a5cfg, None, log)

    # (a) keys whose non-default value must RAISE rather than be ignored
    for key, bad in (("eval_set_source", "random_subset_of_cold_test"),
                     ("val_set", "fresh_random_val"),
                     ("filler_selection", "random"),
                     ("warm_seen_fraction", 2.0),
                     ("match_other_side_coverage", "nonsense"),
                     # design revision 4 E8: a deleted key must not come back silently
                     ("match_distinct_entities", "allow_extra"),
                     ("tolerance_pp", 2.0)):
        cfg = copy.deepcopy(a5cfg)
        cfg[key] = bad
        with pytest.raises((NotImplementedError, ValueError, KeyError)):
            A5mod.build_fold(b, "C1", 0, cfg, None, log)

    # (b) keys whose value must CHANGE the manifest
    cfg = copy.deepcopy(a5cfg)
    cfg["warm_seen_fraction"] = 0.5
    changed = A5mod.build_fold(b, "C1", 0, cfg, None, log)
    assert changed["arms"]["warm"]["warm_seen_fraction_applied"] == 0.5
    assert (changed["arms"]["warm"]["n_eligible_pairs_S"]
            < base["arms"]["warm"]["n_eligible_pairs_S"])

    cfg = copy.deepcopy(a5cfg)
    cfg["eval_pairs_max"] = 800
    capped = A5mod.build_fold(b, "C1", 0, cfg, None, log)
    assert len(capped["eval_pairs"]) == 800 < len(base["eval_pairs"])

    cfg = copy.deepcopy(a5cfg)
    cfg["eval_pairs_min"] = 10**9
    with pytest.raises(SystemExit):
        A5mod.build_fold(b, "C1", 0, cfg, None, log)

    cfg = copy.deepcopy(a5cfg)
    cfg["cold_arm_reuse_tolerance_frac"] = 0.99      # everything becomes reusable
    reused = A5mod.build_fold(b, "C1", 0, cfg, None, log)
    assert reused["arms"]["cold"]["source"] == "reuse_main_grid"
    assert base["arms"]["cold"]["source"] == "train"
    assert "subsample_cold" not in reused["seeds"]   # m9: no seed that did nothing

    cfg = copy.deepcopy(a5cfg)
    cfg["match_train_pairs"] = "exact_by_extra_entities"
    exact = A5mod.build_fold(b, "C1", 0, cfg, None, log)
    assert (exact["matching"]["deficit_pairs"]
            <= base["matching"]["deficit_pairs"])
    assert "extra_filler_entities" in exact["filler_selection_info"]


def test_the_two_deferred_flags_are_verified_from_disk_and_can_fail(tmp_path, a5cfg):
    """audit MAJOR-5 / re-audit RM-3: inside the builder these flags could only
    compare a variable with its own source (`x == x`), so they could never fail. They
    are now recomputed by `verify_written_manifest`, which re-reads the file from disk
    and compares it with the PARENT manifests. This test proves the flags flip."""
    src = (repo_path("") / "src" / "a5_control.py").read_text(encoding="utf-8")
    assert '"VAL_SET_IDENTICAL": True' not in src
    assert '"EVAL_SET_IDENTICAL": True' not in src
    assert '"VAL_SET_IDENTICAL": None' in src        # deferred in the builder

    # the shipped manifests verify clean
    p = datamod.manifest_path("davis", "a5-C1")
    man = A5.verify_written_manifest(p)
    for f in man["folds"]:
        m = f["matching"]
        assert m["VAL_SET_IDENTICAL"] is True
        assert m["EVAL_SET_IDENTICAL"] is True
        assert m["verified_from_disk"] is True
        assert m["ALL_CHECKS_PASS"] is True

    # corrupt val_pairs in a COPY and the flag must flip
    bad = tmp_path / p.name
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["folds"][0]["val_pairs"] = obj["folds"][0]["val_pairs"][:-5]
    bad.write_text(json.dumps(obj), encoding="utf-8")
    checked = A5.verify_written_manifest(bad)
    assert checked["folds"][0]["matching"]["VAL_SET_IDENTICAL"] is False
    assert checked["folds"][0]["matching"]["ALL_CHECKS_PASS"] is False
    assert checked["folds"][1]["matching"]["VAL_SET_IDENTICAL"] is True

    # corrupt eval_pairs (drop one pair) and EVAL_SET_IDENTICAL must flip too
    bad2 = tmp_path / ("x_" + p.name)
    obj2 = json.loads(p.read_text(encoding="utf-8"))
    obj2["folds"][0]["eval_pairs"] = obj2["folds"][0]["eval_pairs"][:-1]
    bad2.write_text(json.dumps(obj2), encoding="utf-8")
    c2 = A5.verify_written_manifest(bad2)
    assert c2["folds"][0]["matching"]["EVAL_SET_IDENTICAL"] is False
    assert c2["folds"][0]["matching"]["EVAL_IS_SUBSET_OF_PARENT_INTERSECTION"] is True
    assert c2["folds"][0]["matching"]["ALL_CHECKS_PASS"] is False

    # and an eval pair that is NOT in the parent intersection is caught as well
    bad3 = tmp_path / ("y_" + p.name)
    obj3 = json.loads(p.read_text(encoding="utf-8"))
    cold = datamod.load_fold("davis", "colddrug", 0)
    outsider = int(np.setdiff1d(cold.train, obj3["folds"][0]["eval_pairs"])[0])
    obj3["folds"][0]["eval_pairs"] = obj3["folds"][0]["eval_pairs"][:-1] + [outsider]
    bad3.write_text(json.dumps(obj3), encoding="utf-8")
    c3 = A5.verify_written_manifest(bad3)
    assert c3["folds"][0]["matching"]["EVAL_IS_SUBSET_OF_PARENT_INTERSECTION"] is False
    assert c3["folds"][0]["matching"]["ALL_CHECKS_PASS"] is False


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
    assert f.train.size == 19067          # N*(0) of design 8.2.4, Davis C1 fold 0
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


def _fake_run(root, run_id, dataset, regime, fold, setting, arm, pairs, y, pred,
              params, mse=None, flagged=False, criterion2=False):
    """Write a minimal but REAL run directory (the three files decompose() reads).

    `flagged` / `criterion2` stamp the design 8.4.1 run-time flags that the cell-level
    rule of 8.4.1 G5 -- and therefore 8.4.2 condition 2 -- is computed from.
    """
    import polars as pl

    d = root / run_id
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"split": ["test"] * len(pairs),
                  "pair_id": list(map(int, pairs)),
                  "drug_id": ["d"] * len(pairs), "target_id": ["t"] * len(pairs),
                  "y": list(map(float, y)), "y_pred": list(map(float, pred)),
                  "is_censored": [False] * len(pairs)}).write_parquet(
        d / "predictions.parquet")
    (d / "config.json").write_text(json.dumps({
        "run_id": run_id, "params": params, "git": {"commit": "0" * 40},
        "manifest": {"sha256": "x" * 64}, "env": {"timestamp": "2026-01-01T00:00:00"},
    }), encoding="utf-8")
    m = float(np.mean((np.asarray(pred) - np.asarray(y)) ** 2)) if mse is None else mse
    reasons = ((["does_not_beat_constant_predictor_on_val"] if flagged else [])
               + (["best_epoch_is_first_while_training_loss_still_falling"]
                  if criterion2 else []))
    (d / "metrics.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "regime": regime, "fold": fold,
        "setting": setting, "arm": arm, "params_source": "hpo", "params": params,
        "cost": {"training_failure": bool(reasons),
                 "training_failure_reasons": reasons,
                 "beats_constant_on_val": not flagged,
                 "best_epoch_is_first": bool(criterion2),
                 "val_mse": 0.5, "best_epoch": 1 if criterion2 else 20,
                 "val_reference_levels": {
                     "const_predictor_mse": 1.0, "const_predictor_best_mse": 1.0,
                     "noise_floor": {"mse_floor": 0.0, "n_pairs_in_multi_cells": 0},
                     "ci_ceiling": {"ci_ceiling": 1.0}}},
        "metrics": {"test": {
            "global": {"n": len(pairs), "mse": m, "ci": 0.7, "pearson": 0.5,
                       "spearman": 0.5, "kendall_tau_b": 0.4, "rm2": 0.3,
                       "ci_components": {"Z": 1, "tied_pred": 0,
                                         "n_pairs_tied_label": 0}},
            "reference_levels": {"const_predictor_mse": 1.0,
                                 "const_predictor_best_mse": 1.0,
                                 "noise_floor": {"mse_floor": 0.0,
                                                 "n_pairs_in_multi_cells": 0},
                                 "ci_ceiling": {"ci_ceiling": 1.0}},
        }},
    }), encoding="utf-8")
    return d


def test_decompose_really_runs_and_the_identity_holds(tmp_path, a5cfg):
    """audit MAJOR-6: the previous test only re-derived `a-c = (a-b)+(b-c)` from its
    own arithmetic and never touched `decompose()` or `_mse_on`. This one writes three
    real run directories for an existing fold-cell, calls `decompose()`, and checks
    the published columns.
    """
    import a5_control as A5mod

    man = datamod.read_manifest("davis", "a5-C1")
    fentry = man["folds"][0]
    E = np.asarray(fentry["eval_pairs"], dtype=np.int64)
    b = datamod.load_bundle("davis")
    y = b.y[E]
    rng = np.random.default_rng(3)
    setting = a5cfg["settings_map"]["M3"]
    params = {"hidden": 512, "lr": 0.001, "dropout": 0.2, "n_layers": 3}
    root = tmp_path / "runs"
    _fake_run(root, "A_cold", "davis", "a5-C1", 0, setting, "cold", E, y,
              y + rng.normal(0, 0.9, E.size), params)
    _fake_run(root, "B_warm", "davis", "a5-C1", 0, setting, "warm", E, y,
              y + rng.normal(0, 0.5, E.size), params)
    _fake_run(root, "C_full", "davis", "random", 0, setting, None, E, y,
              y + rng.normal(0, 0.3, E.size), params)
    # the main-grid cold run: a LARGER test block (the full cold fold), so the
    # reconciliation column cannot coincide with mse_cold_E (audit C2)
    cold_test = np.asarray(
        datamod.load_fold("davis", "colddrug", 0).test, dtype=np.int64)
    _fake_run(root, "D_coldmain", "davis", "colddrug", 0, setting, None, cold_test,
              b.y[cold_test], b.y[cold_test] + rng.normal(0, 1.1, cold_test.size),
              params)

    out = tmp_path / "a5_decomposition.csv"
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=out)
    assert out.is_file() and tab.height == 1
    r = tab.row(0, named=True)
    assert r["identity_residual"] < 1e-9
    assert r["nu"] + r["delta"] == pytest.approx(r["T_E"], abs=1e-12)
    assert r["n_eval"] == E.size
    assert r["run_id_cold"] == "A_cold" and r["run_id_warm"] == "B_warm"
    assert r["run_id_full"] == "C_full"
    # C2: the reconciliation column comes from the main-grid cold run on the FULL
    # cold test block and therefore differs from mse_cold_E
    assert r["mse_cold_full_test_run_id"] == "D_coldmain"
    assert r["mse_cold_full_test"] != pytest.approx(r["mse_cold_E"], abs=1e-9)
    assert r["mse_cold_full_test_is_matched_arm"] is False
    assert 0.0 < r["eval_frac_of_cold_test"] < 1.0
    # design 11.0: the floors are recomputed on E(k)
    assert r["const_floor_mse_E"] > 0 and r["noise_floor_mse_E"] >= 0


def _three_arm_runs(root, E, y, preds, setting, params=None, fold=0,
                    cold_arm_flagged=False, parent_flagged=False, crit2_arms=()):
    """Write the three A5 arms plus the parent main-grid cold run for one fold."""
    params = params or {"hidden": 512}
    _fake_run(root, f"A_cold_f{fold}", "davis", "a5-C1", fold, setting, "cold", E, y,
              preds[0], params, flagged=cold_arm_flagged,
              criterion2="cold" in crit2_arms)
    _fake_run(root, f"B_warm_f{fold}", "davis", "a5-C1", fold, setting, "warm", E, y,
              preds[1], params, criterion2="warm" in crit2_arms)
    _fake_run(root, f"C_full_f{fold}", "davis", "random", fold, setting, None, E, y,
              preds[2], params, criterion2="full" in crit2_arms)
    _parent_cold_fold(root, setting, fold, params, flagged=parent_flagged)


def _parent_cold_fold(root, setting, fold, params=None, flagged=False):
    """One fold of the PARENT main-grid cold cell (design 8.4.2 condition 2 (a))."""
    cold_test = np.asarray(datamod.load_fold("davis", "colddrug", fold).test,
                           dtype=np.int64)
    b = datamod.load_bundle("davis")
    _fake_run(root, f"D_coldmain_f{fold}", "davis", "colddrug", fold, setting, None,
              cold_test, b.y[cold_test], b.y[cold_test] + 0.3,
              params or {"hidden": 512}, flagged=flagged)


def _all_folds(root, setting, noise, a5cfg, seed=0, cold_arm_flagged_folds=(),
               parent_flagged_folds=(), parent_extra_folds=(), crit2_arms=(),
               preds_fn=None):
    """design 8.4.2 condition 5: the gate is decided on the bootstrap POOLED over the
    three folds (42 units on Davis C1), so a fixture must write all of them.

    `parent_extra_folds` adds main-grid cold folds beyond the three A5 ones, so the
    parent cell can be given its real five-fold shape and a minority / majority flag
    pattern under design 8.4.1 G5.
    """
    b = datamod.load_bundle("davis")
    man = datamod.read_manifest("davis", "a5-C1")
    rng = np.random.default_rng(seed)
    for fentry in man["folds"]:
        k = int(fentry["fold"])
        E = np.asarray(fentry["eval_pairs"], dtype=np.int64)
        y = b.y[E]
        preds = (preds_fn(y, E, rng) if preds_fn is not None else
                 [y + rng.normal(0, noise[0], E.size),
                  y + rng.normal(0, noise[1], E.size),
                  y + rng.normal(0, noise[2], E.size)])
        _three_arm_runs(root, E, y, preds, setting, fold=k,
                        cold_arm_flagged=(k in cold_arm_flagged_folds),
                        parent_flagged=(k in parent_flagged_folds),
                        crit2_arms=crit2_arms)
    for k in parent_extra_folds:
        _parent_cold_fold(root, setting, k, flagged=(k in parent_flagged_folds))


def test_nu_share_is_suppressed_when_the_T_E_interval_contains_zero(tmp_path, a5cfg):
    """design 8.4.2 condition 3 must be decided by a REAL grouped-bootstrap interval.

    The earlier implementation treated the condition as satisfied as soon as
    `src/stats.py` existed as a file, which would have published `nu_share` with no
    inference behind it the moment that module was committed. This test builds a case
    where every other condition passes and only the interval fails: the COLD and FULL
    arms are given the same prediction quality, so `T_E ~ 0` and its CI straddles zero.
    """
    import a5_control as A5mod

    root = tmp_path / "runs"
    # cold and full are statistically indistinguishable => T_E ~ 0, all three arms far
    # below the floor, all three folds present so the pooled n_units clears 30
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.05, 0.04, 0.05), a5cfg, seed=11)
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root,
                          out_csv=tmp_path / "d.csv")
    assert tab.height == 3                                    # one row per fold
    r = tab.row(0, named=True)
    assert r["all_arms_beat_constant_on_E"] is True            # condition 1 passes
    assert r["arms_flagged_criterion2"] == ""                  # condition 2 passes
    assert r["parent_cold_cell_quarantined"] is False
    assert r["identity_residual"] < 1e-9                       # condition 4 passes
    assert r["n_bootstrap_units"] == 42                        # design 8.4.2 cond. 5
    assert r["units_disjoint_across_folds"] is True
    assert r["T_E_gate_scope"] == "pooled_over_folds"
    assert r["T_E_ci_low"] < 0.0 < r["T_E_ci_high"]             # the interval has zero
    assert r["T_E_gate_passes"] is False
    assert r["nu_share"] is None
    assert "T_E" in r["nu_share_suppressed_reason"]
    assert "(3/5)" in r["nu_share_suppressed_reason"]


def test_nu_share_is_published_when_all_four_conditions_hold(tmp_path, a5cfg):
    """The complement: a clear cold-start gap, all arms beating the floor, no
    quarantine and an interval away from zero -> nu_share IS reported."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    # a clear ordering cold > warm > full, all below the floor, all three folds
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5)
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "d2.csv")
    r = tab.row(0, named=True)
    assert r["all_arms_beat_constant_on_E"] is True
    assert r["parent_cold_cell_quarantined"] is False
    assert r["n_bootstrap_units"] == 42 and r["T_E_ci_method"].startswith("BCa")
    assert r["T_E_gate_passes"] is True and r["T_E_ci_low"] > 0.0
    assert r["nu_share"] == pytest.approx(r["nu"] / r["T_E"])
    assert r["nu_share_suppressed_reason"] is None
    # the identity must hold for every bootstrap replicate, not only at the point
    assert r["identity_residual_max_replicate"] < 1e-9
    # the floor ratios are published raw so another threshold needs no re-run
    assert 0.0 < r["floor_ratio_E_full"] < r["floor_ratio_E_warm"] < 1.0


def test_each_arm_is_judged_against_its_own_constant_predictor(a5cfg):
    """audit A4-M1: three arms, three floors.

    design 8.4.2 condition 1 is `y_hat = mean(y_train)` *of the arm being judged*, and
    the arms have different training sets by construction. A single shared floor made
    the COLD ratio wrong by +1.2 % on a gate whose margin is 1 %. The expected values
    are the auditor's independent re-derivation on the committed _VERIFY runs.
    """
    import polars as pl

    p = repo_path("results") / "a5_decomposition_VERIFY.csv"
    if not p.is_file():
        pytest.skip("results/a5_decomposition_VERIFY.csv not generated yet")
    r = pl.read_csv(p).row(0, named=True)
    assert r["const_floor_E_cold"] == pytest.approx(1.103378, abs=5e-6)
    assert r["const_floor_E_warm"] == pytest.approx(1.090177, abs=5e-6)
    assert r["const_floor_E_full"] == pytest.approx(1.087343, abs=5e-6)
    assert r["floor_ratio_E_cold"] == pytest.approx(1.058968, abs=5e-6)
    assert r["floor_ratio_E_warm"] == pytest.approx(0.544610, abs=5e-6)
    assert r["floor_ratio_E_full"] == pytest.approx(0.466744, abs=5e-6)
    # the three floors really are distinct, so one shared value cannot be right
    assert len({round(r[f"const_floor_E_{a}"], 9)
                for a in ("cold", "warm", "full")}) == 3
    # and the arms' training-set sizes differ exactly as the construction says
    assert r["n_train_pairs_cold"] == r["n_train_pairs_warm"] == 19067
    assert r["n_train_pairs_full"] == 20609
    # the published reason quotes the per-arm numbers, not a shared floor
    assert "vs floor 1.103378" in r["nu_share_suppressed_reason"]


def test_decompose_aborts_when_the_arms_differ_in_hyperparameters(tmp_path, a5cfg):
    """audit C3 part 3: a hyperparameter difference between COLD and WARM is loaded
    straight into nu and the identity still holds, so this gate is the only thing
    that can catch it."""
    import a5_control as A5mod

    man = datamod.read_manifest("davis", "a5-C1")
    E = np.asarray(man["folds"][0]["eval_pairs"], dtype=np.int64)
    b = datamod.load_bundle("davis")
    y = b.y[E]
    setting = a5cfg["settings_map"]["M3"]
    root = tmp_path / "runs"
    _fake_run(root, "A_cold", "davis", "a5-C1", 0, setting, "cold", E, y, y,
              {"hidden": 512})
    _fake_run(root, "B_warm", "davis", "a5-C1", 0, setting, "warm", E, y, y,
              {"hidden": 1024})          # <-- different
    _fake_run(root, "C_full", "davis", "random", 0, setting, None, E, y, y,
              {"hidden": 512})
    with pytest.raises(SystemExit):
        A5mod.decompose(a5cfg, ["davis"], run_root=root,
                        out_csv=tmp_path / "x.csv")


def test_mse_on_rejects_a_mismatched_evaluation_set(tmp_path, a5cfg):
    """audit MAJOR-6 / m4: `_mse_on` must refuse an arm that is missing even one
    evaluation pair, and must only read `split == "test"` rows."""
    import a5_control as A5mod

    man = datamod.read_manifest("davis", "a5-C1")
    E = np.asarray(man["folds"][0]["eval_pairs"], dtype=np.int64)
    b = datamod.load_bundle("davis")
    root = tmp_path / "runs"
    short = E[:-1]
    d = _fake_run(root, "short", "davis", "a5-C1", 0, "M3_mlp", "warm", short,
                  b.y[short], b.y[short], {})
    with pytest.raises(SystemExit):
        A5mod._mse_on(d, E, b.y)
    full = _fake_run(root, "full", "davis", "a5-C1", 0, "M3_mlp", "warm", E,
                     b.y[E], b.y[E], {})
    assert A5mod._mse_on(full, E, b.y) == pytest.approx(0.0)


def test_identity_tolerance_is_configured_not_hard_coded(a5cfg):
    assert a5cfg["identity_tolerance"] <= 1e-9


# ------------------------------------------- design 8.4.2 condition 2 (revision 8, J2)
def test_a_minority_flagged_parent_cell_SATISFIES_condition_2_clause_a(tmp_path, a5cfg):
    """design 8.4.2 condition 2 (a) + 8.4.1 G5 / required-response item 3 (J4).

    THIS IS THE TEST THAT FAILS ON `.any()`. "Quarantined" in condition 2 means
    8.4.1's MAJORITY row and nothing else: a minority-flagged parent publishes an
    all-folds mean, so there IS a published collapse to decompose, and the clause is
    satisfied. The earlier implementation read "the parent has ANY flagged fold" and
    suppressed the share of a gap the main table publishes, on flags computed on the
    parent's VALIDATION folds (error class A3-C3) for runs that are in part different
    runs. What the design requires instead is that the row CARRY the parent's flag
    sentence, so the fields a table generator needs are checked here too.
    """
    import a5_control as A5mod

    root = tmp_path / "runs"
    # a clear cold-start gap so conditions 1 and 3-6 all pass, and a parent cold cell
    # with 2 of its 5 folds flagged -- the measured shape of davis/colddrug M3_mlp
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               parent_flagged_folds=(1, 3), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "m.csv")
    r = tab.row(0, named=True)
    assert r["parent_cold_cell_status"] == "flagged_minority"
    assert r["parent_cold_cell_n_folds"] == 5
    assert r["parent_cold_cell_n_folds_flagged"] == 2
    assert r["parent_cold_cell_flagged_folds"] == "1,3"
    assert r["parent_cold_cell_minority_flagged"] is True
    assert r["parent_cold_cell_quarantined"] is False      # NOT majority => satisfied
    # the clause is satisfied and the share is published ...
    assert r["condition2_passes"] is True
    assert r["nu_share_suppressed_reason"] is None
    assert r["nu_share"] == pytest.approx(r["nu"] / r["T_E"])
    # ... but it may never be printed without the parent's flag sentence
    assert (r["parent_cold_cell_flag_sentence"]
            == "2 of 5 folds did not beat the training mean on validation (folds 1, 3)")
    assert r["parent_cold_cell_flag_sentence"] in r["nu_share_mandatory_note"]
    # design 8.4.2 L6: and the components stay too -- the withholding path binds at
    # MAJORITY-quarantine, exactly where this clause does (an `.any()` reading there
    # would withhold the decomposition of a gap the main table publishes)
    assert r["components_withheld"] is False
    assert r["nu"] is not None and r["delta"] is not None and r["T_E"] is not None


def test_a_majority_quarantined_parent_cell_FAILS_condition_2_clause_a(tmp_path, a5cfg):
    """The boundary the clause really binds at: 3 of 5 flagged folds means the parent
    publishes NO mean, so the A5 block would become the only cold number in print for
    that (dataset, setting) and would smuggle a withheld result back in."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               parent_flagged_folds=(0, 1, 3), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "M.csv")
    r = tab.row(0, named=True)
    assert r["parent_cold_cell_status"] == "quarantined_majority"
    assert r["parent_cold_cell_n_folds_flagged"] == 3
    assert r["parent_cold_cell_quarantined"] is True
    assert r["condition2_passes"] is False
    assert r["nu_share"] is None
    assert "(2a)" in r["nu_share_suppressed_reason"]
    assert "MAJORITY-quarantined" in r["nu_share_suppressed_reason"]


def test_a_majority_quarantined_a5_cold_arm_cell_FAILS_clause_b(tmp_path, a5cfg):
    """design 8.4.2 condition 2 (b): the A5 COLD arm's OWN cell, judged over its own
    n_folds. 2 of 3 is already a majority (floor(3/2) = 1), which is exactly why
    `davis/C1/M3_mlp` stays suppressed after J2 even with a clean parent."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               cold_arm_flagged_folds=(0, 2), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "b.csv")
    r = tab.row(0, named=True)
    assert r["parent_cold_cell_status"] == "clean"          # the parent is clean ...
    assert r["parent_cold_cell_quarantined"] is False
    assert r["a5_cold_arm_cell_status"] == "quarantined_majority"   # ... the arm is not
    assert r["a5_cold_arm_cell_n_folds"] == 3
    assert r["a5_cold_arm_cell_n_folds_flagged"] == 2
    assert r["a5_cold_arm_cell_flagged_folds"] == "0,2"
    assert r["condition2_passes"] is False
    assert r["nu_share"] is None
    assert "(2b)" in r["nu_share_suppressed_reason"]


def test_a_minority_flagged_a5_cold_arm_cell_satisfies_clause_b_and_carries_its_note(
        tmp_path, a5cfg):
    """1 of 3 is a minority, so clause (b) is satisfied -- and the arm cell's flag
    sentence travels with the published share just as the parent's does."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               cold_arm_flagged_folds=(2,), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "n.csv")
    r = tab.row(0, named=True)
    assert r["a5_cold_arm_cell_status"] == "flagged_minority"
    assert r["condition2_passes"] is True
    assert r["nu_share_suppressed_reason"] is None
    assert ("1 of 3 folds did not beat the training mean on validation (folds 2)"
            in r["nu_share_mandatory_note"])
    # design 8.4.2 L6: the withholding of the COMPONENTS binds at the SAME boundary as
    # the clause itself. A minority-flagged arm cell publishes a mean, so there is a
    # published collapse to decompose and nu, delta and T_E stay in print -- an
    # `.any()` reading in the withholding path would delete them here.
    assert r["components_withheld"] is False
    assert r["components_withheld_reason"] is None
    assert r["nu"] is not None and r["delta"] is not None and r["T_E"] is not None


def test_condition_2_clause_c_still_bites_per_arm(tmp_path, a5cfg):
    """Clause (c) is the one fold-level member of condition 2: criterion 2 depends on
    no distributional match, so it applies to every arm of the row."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               crit2_arms=("warm",), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "c.csv")
    r = tab.row(0, named=True)
    assert r["arms_flagged_criterion2"] == "warm"
    assert r["condition2_passes"] is False
    assert r["nu_share"] is None
    assert "(2c)" in r["nu_share_suppressed_reason"]


# ------------------------------------------- design 8.4.2 condition 6 (revision 8, J3)
def test_a_negative_delta_withholds_the_share_with_the_declared_reason(tmp_path, a5cfg):
    """design 8.4.2 condition 6: where delta < 0 the WARM arm scored WORSE than the
    FULL arm on the same E(k), so nu > T_E and the ratio's complement is negative -- it
    is not a share of anything. The trigger is a SIGN, and the reason string is
    machine-readable. nu, delta, T_E and the RAW ratio are still printed."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    # cold worst, FULL worse than WARM => delta = mse_warm - mse_full < 0
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.05, 0.25), a5cfg, seed=5,
               parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "d6.csv")
    for r in tab.iter_rows(named=True):
        assert r["delta"] < 0.0 and r["delta_negative"] is True
        assert r["nu"] > r["T_E"]
        assert r["nu_share"] is None
        assert "delta_negative_share_not_defined" in r["nu_share_suppressed_reason"]
        # nothing is hidden: the raw ratio is still published, above 1
        assert r["nu_over_T_E_raw"] == pytest.approx(r["nu"] / r["T_E"])
        assert r["nu_over_T_E_raw"] > 1.0
        # condition 2 is NOT what suppressed this row
        assert r["condition2_passes"] is True


def test_a_delta_interval_containing_zero_annotates_but_does_not_withhold(tmp_path,
                                                                         a5cfg):
    """design 8.4.2's companion flag: a point ratio above 1 is undefined as a share (an
    arithmetic fact), while an interval touching 0 is uncertainty about the complement
    (a statistical one). The first removes the number, the second annotates it."""
    import a5_control as A5mod

    b = datamod.load_bundle("davis")

    def preds(y, E, rng):
        # COLD far worse (T_E away from zero) while WARM and FULL are two independent
        # draws of the SAME quality, so delta is tiny and its interval straddles 0
        a = y + rng.normal(0, 0.25, E.size)
        c = y + rng.normal(0, 0.25, E.size)
        worse, better = ((a, c) if np.mean((a - y) ** 2) >= np.mean((c - y) ** 2)
                         else (c, a))
        return [y + rng.normal(0, 0.60, E.size), worse, better]   # delta >= 0 by order

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], None, a5cfg, seed=17,
               parent_extra_folds=(3, 4), preds_fn=preds)
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "d7.csv")
    r = tab.row(0, named=True)
    assert b is not None
    assert r["delta"] >= 0.0 and r["delta_negative"] is False
    assert r["delta_ci_low"] <= 0.0 <= r["delta_ci_high"]
    assert r["delta_ci_contains_zero"] is True
    # published, WITH the mandatory note -- not withheld
    assert r["nu_share_suppressed_reason"] is None
    assert r["nu_share"] == pytest.approx(r["nu"] / r["T_E"])
    assert "not measurably positive" in r["nu_share_mandatory_note"]


def test_condition_6_is_also_evaluated_on_the_pooled_row(tmp_path, a5cfg):
    """design 8.4.2 condition 6 "is evaluated on all 16 POOLED rows rather than on the
    two where it bites" -- and the two numbers the ruling removes
    (`davis/C2/C1b_rf_ecfp_aac` 1.0319, `kiba/C1/M3_mlp` 1.0244) are pooled ones. The
    verdict therefore travels in the CSV at the pooled level too, so the pooled share
    cannot be re-derived from the per-fold rows without its suppression reason."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    # WARM worse than FULL in every fold => pooled delta < 0 as well
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.05, 0.25), a5cfg, seed=5,
               parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "p.csv")
    for r in tab.iter_rows(named=True):
        assert r["pooled_delta_negative"] is True
        assert r["nu_share_pooled"] is None
        assert ("delta_negative_share_not_defined"
                in r["nu_share_pooled_suppressed_reason"])
        assert r["nu_over_T_E_pooled_raw"] > 1.0        # printed, but not as a share
        assert r["nu_share_suppressed_codes"] == "6"

    # the complement: a clean cell publishes the pooled share with no reason
    root2 = tmp_path / "runs2"
    _all_folds(root2, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               parent_extra_folds=(3, 4))
    tab2 = A5mod.decompose(a5cfg, ["davis"], run_root=root2,
                           out_csv=tmp_path / "p2.csv")
    r2 = tab2.row(0, named=True)
    assert r2["pooled_delta_negative"] is False
    assert r2["nu_share_pooled_suppressed_reason"] is None
    assert r2["nu_share_pooled"] == pytest.approx(r2["nu_over_T_E_pooled_raw"])


def test_a_fold_blocked_by_another_condition_also_blocks_the_pooled_share(tmp_path,
                                                                         a5cfg):
    """A pooled share built out of folds that are not decomposable is not decomposable
    either, and design 8.4.1 forbids averaging the survivors."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               crit2_arms=("warm",), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "q.csv")
    r = tab.row(0, named=True)
    assert r["nu_share_suppressed_codes"] == "2c"
    assert r["nu_share_pooled"] is None
    assert "2c" in r["nu_share_pooled_suppressed_reason"]


# ----------------------------- design 8.4.2 L6 (revision 8b, audit 6 M3): WHICH failures
# ----------------------------- withhold the COMPONENTS and not only the share
def _cold_arm_at_the_floor(bad_fold_index):
    """A `preds_fn` whose COLD arm fails design 8.4.2 condition 1 on ONE fold only.

    `_all_folds` calls `preds_fn` once per manifest fold in order, so the call counter
    selects the fold. On that fold the COLD arm predicts a far-off constant, i.e. it is
    worse than the constant predictor on E(k) and cannot clear the 1 % margin.
    """
    state = {"i": -1}

    def preds(y, E, rng):
        state["i"] += 1
        cold = (np.full(E.size, float(np.mean(y)) + 5.0) if state["i"] == bad_fold_index
                else y + rng.normal(0, 0.50, E.size))
        return [cold, y + rng.normal(0, 0.25, E.size), y + rng.normal(0, 0.05, E.size)]

    return preds


def test_clause_a_majority_quarantine_withholds_nu_delta_AND_T_E(tmp_path, a5cfg):
    """design 8.4.2 L6, clause (a). FAILS ON THE PRE-8b BEHAVIOUR, which printed the
    components with a flag and suppressed only the share.

    `nu = mse_cold_E - mse_warm_E` has `mse_cold_E` in its numerator, and 8.4.1 G5
    withholds that mean from the main table for a majority-quarantined cell. Printing a
    difference built on a mean we refuse to publish lets the withheld quantity back in
    through the A5 table.
    """
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               parent_flagged_folds=(0, 1, 3), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "wa.csv")
    for r in tab.iter_rows(named=True):
        assert r["parent_cold_cell_quarantined"] is True
        assert r["a5_cold_arm_cell_quarantined"] is False
        assert r["components_withheld"] is True
        assert r["components_withheld_codes"] == "2a"
        assert r["components_withheld_reason"] == (
            "not computable (parent main-grid colddrug cell majority-quarantined, "
            "3 of 5 folds)")
        # the components themselves are gone, not only the share
        assert r["nu"] is None and r["delta"] is None and r["T_E"] is None
        assert r["nu_share"] is None and r["nu_over_T_E_raw"] is None
        # and so are the pooled components Table 6 prints, plus their intervals
        for c in ("T_E_pooled_point", "nu_pooled_point", "delta_pooled_point",
                  "nu_over_T_E_pooled_raw", "T_E_ci_low", "T_E_ci_high",
                  "nu_ci_low", "nu_ci_high", "delta_ci_low", "delta_ci_high"):
            assert r[c] is None, c


def test_clause_b_majority_quarantine_withholds_nu_delta_AND_T_E(tmp_path, a5cfg):
    """design 8.4.2 L6, clause (b) -- the measured case: `davis/C1/M3_mlp`'s A5 COLD arm
    cell is majority-quarantined 2 of 3, and the ruling removes its nu (+0.359474),
    delta (+0.063263) and T_E (+0.422737) from Table 6. The declared sentence is the
    design's own wording."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               cold_arm_flagged_folds=(0, 2), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "wb.csv")
    for r in tab.iter_rows(named=True):
        assert r["a5_cold_arm_cell_quarantined"] is True
        assert r["parent_cold_cell_quarantined"] is False      # clause (a) is satisfied
        assert r["components_withheld"] is True
        assert r["components_withheld_codes"] == "2b"
        assert r["components_withheld_reason"] == (
            "not computable (A5 COLD arm majority-quarantined, 2 of 3 folds)")
        assert r["nu"] is None and r["delta"] is None and r["T_E"] is None
        # the withholding is applied LAST, so the pooled verdict is still decided on the
        # real numbers and keeps the condition that actually bit, instead of degrading
        # to "pooled_inference_unavailable"
        assert r["nu_share_suppressed_codes"] == "2b"
        assert "per-fold condition(s) 2b" in r["nu_share_pooled_suppressed_reason"]
        assert "pooled_inference_unavailable" not in \
            r["nu_share_pooled_suppressed_reason"]


def test_clause_c_suppresses_the_share_only_and_keeps_the_components(tmp_path, a5cfg):
    """Clause (c) is a FOLD-level validity flag on an arm of this row, not a
    majority-quarantine of a cell, so design 8.4.2 L6's second bullet does not reach it:
    the share goes, the components stay."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               crit2_arms=("warm",), parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "wc.csv")
    r = tab.row(0, named=True)
    assert r["condition2_passes"] is False and r["arms_flagged_criterion2"] == "warm"
    assert r["components_withheld"] is False
    assert r["components_withheld_reason"] is None
    assert r["nu"] is not None and r["delta"] is not None and r["T_E"] is not None


def test_a_condition_1_failure_alone_still_prints_the_components(tmp_path, a5cfg):
    """design 8.4.2 L6, first bullet -- THE REGRESSION TEST FOR `davis/C1/M1_deepdta`.

    It fails condition 1 in 1 of 3 folds, so its share stays suppressed while nu, delta
    and T_E keep printing with the flag. A condition-1 failure is about the quality of a
    quantity in a cell that is itself publishable; it must not be swept into L6's
    withholding path.
    """
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], None, a5cfg, seed=5,
               parent_extra_folds=(3, 4), preds_fn=_cold_arm_at_the_floor(2))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "w1.csv")
    bad = [r for r in tab.iter_rows(named=True)
           if r["all_arms_beat_constant_on_E"] is False]
    assert len(bad) == 1                      # condition 1 fails in 1 of 3 folds
    r = bad[0]
    assert r["arm_beats_constant_on_E_cold"] is False
    assert "(1)" in r["nu_share_suppressed_reason"]
    assert r["nu_share"] is None                              # the share is suppressed
    # ... and the components are NOT
    assert r["components_withheld"] is False
    assert r["components_withheld_codes"] is None
    assert r["nu"] is not None and r["delta"] is not None and r["T_E"] is not None
    assert r["nu"] + r["delta"] == pytest.approx(r["T_E"], abs=1e-12)
    # no cell is majority-quarantined here, so L6's second bullet cannot apply
    assert r["parent_cold_cell_quarantined"] is False
    assert r["a5_cold_arm_cell_quarantined"] is False
    # every row of the cell keeps its components, including the two clean folds
    assert all(x["components_withheld"] is False for x in tab.iter_rows(named=True))


def test_a_condition_6_failure_alone_still_prints_the_components(tmp_path, a5cfg):
    """design 8.4.2 L6, first bullet, for condition 6: a negative delta makes the RATIO
    undefined as a share, which says nothing about whether the cell is publishable."""
    import a5_control as A5mod

    root = tmp_path / "runs"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.05, 0.25), a5cfg, seed=5,
               parent_extra_folds=(3, 4))
    tab = A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=tmp_path / "w6.csv")
    for r in tab.iter_rows(named=True):
        assert r["delta_negative"] is True and r["nu_share"] is None
        assert "delta_negative_share_not_defined" in r["nu_share_suppressed_reason"]
        assert r["components_withheld"] is False
        assert r["nu"] is not None and r["delta"] is not None and r["T_E"] is not None
        # condition 6 explicitly keeps the raw ratio in print
        assert r["nu_over_T_E_raw"] == pytest.approx(r["nu"] / r["T_E"])


def test_the_per_fold_diagnostics_survive_in_the_csv_for_a_withheld_row(tmp_path,
                                                                        a5cfg):
    """design 8.4.2 L6: "the row prints `not computable (...)` with the per-fold
    diagnostics remaining in `results/a5_decomposition.csv`". Withholding the published
    components may not take the audit trail with it -- the three arm MSEs on E(k), the
    per-arm floors and ratios, the identity residual, the cell statuses, the
    flagged-fold lists and the run ids must all still be there, read back FROM THE FILE.
    """
    import polars as pl

    import a5_control as A5mod

    root = tmp_path / "runs"
    out = tmp_path / "wd.csv"
    _all_folds(root, a5cfg["settings_map"]["M3"], (0.50, 0.25, 0.05), a5cfg, seed=5,
               cold_arm_flagged_folds=(0, 2), parent_extra_folds=(3, 4))
    A5mod.decompose(a5cfg, ["davis"], run_root=root, out_csv=out)
    r = pl.read_csv(out).sort("fold").row(0, named=True)
    assert r["components_withheld"] is True
    assert r["T_E"] is None and r["nu"] is None and r["delta"] is None
    for c in ("mse_cold_E", "mse_warm_E", "mse_full_E", "const_floor_E_cold",
              "const_floor_E_warm", "const_floor_E_full", "floor_ratio_E_cold",
              "floor_ratio_E_warm", "floor_ratio_E_full", "identity_residual",
              "n_eval", "matched_train_pairs", "const_floor_mse_E",
              "mse_cold_full_test"):
        assert r[c] is not None, c
    assert r["identity_residual"] < 1e-9
    assert r["a5_cold_arm_cell_status"] == "quarantined_majority"
    assert r["a5_cold_arm_cell_flagged_folds"] == "0,2"
    assert r["a5_cold_arm_cell_flag_sentence"]
    assert r["run_id_cold"] and r["run_id_warm"] and r["run_id_full"]
    # the withheld components are exactly recoverable from the diagnostics, which is
    # why withholding the published number costs the audit trail nothing
    assert (r["mse_cold_E"] - r["mse_warm_E"]) + (r["mse_warm_E"] - r["mse_full_E"]) \
        == pytest.approx(r["mse_cold_E"] - r["mse_full_E"], abs=1e-12)


def test_the_gate_enumerates_six_conditions(a5cfg):
    """design 8.4.2 "Gate -- six conditions as of revision 8": the count is a fact of
    the code and of every row, not a sentence in a docstring."""
    import a5_control as A5mod

    assert len(A5mod.NU_SHARE_GATE_CONDITIONS) == 6
    assert [c.split()[0] for c in A5mod.NU_SHARE_GATE_CONDITIONS] == list("123456")
    assert "delta >= 0" in A5mod.NU_SHARE_GATE_CONDITIONS[5]
    # clause (a), (b) and (c) of condition 2 are all named in condition 2's text
    assert all(x in A5mod.NU_SHARE_GATE_CONDITIONS[1] for x in ("(a)", "(b)", "(c)"))
    assert "majority-quarantined" in A5mod.NU_SHARE_GATE_CONDITIONS[1]
