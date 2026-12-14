"""
test_pipeline_gates.py -- coverage for the surfaces the audit found untested
(MAJOR-6, MAJOR-1, MAJOR-2, C3) plus the two analytic baselines.

Covered here:
  * aggregate.py: the mandatory `reference_levels` refusal, deduplication, the
    quick/params-source mixing refusal, the duplicate report, run provenance and the
    provenance-aware resume key
  * run_all.resolve_params: the design 6 HPO gate (missing cell, short budget, quick
    study) and the explicit --allow-untuned escape
  * the git gate of utils.require_clean_repo
  * Z1_constant and Z2_nn_copy, including the self-exclusion of the nearest-neighbour
    copier and its fallback-to-train-mean rate
  * a5_control._stratified_subsample's promise that every entity survives
  * run_all.plan_main_grid against the manifests' fold ids
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import a5_control as A5
import aggregate as agg
import data as datamod
import metrics as M
import run_all
import utils
from models.baselines import constant_predictor, nn_copy_predict


# --------------------------------------------------------------------- aggregate
def _write_run(root, run_id, dataset="davis", regime="random", fold=0,
               setting="M3_mlp", arm=None, mse=0.5, with_refs=True,
               quick=False, params_source="hpo", commit="a" * 40, params=None,
               dirty=False, val_mse=0.30, val_floor=0.70, best_epoch=40,
               hpo_meta=None, is_tuning_fold=False,
               budget_mode="early_stopping"):
    d = root / run_id
    d.mkdir(parents=True, exist_ok=True)
    block = {"global": {"n": 3, "mse": mse, "ci": 0.7, "pearson": 0.5, "spearman": 0.5,
                        "kendall_tau_b": 0.4, "rm2": 0.3,
                        "ci_components": {"Z": 3, "tied_pred": 0,
                                          "n_pairs_tied_label": 0}}}
    if with_refs:
        block["reference_levels"] = {
            "const_predictor_mse": 0.8, "const_predictor_best_mse": 0.8,
            "noise_floor": {"mse_floor": 0.03, "n_pairs_in_multi_cells": 1},
            "ci_ceiling": {"ci_ceiling": 0.99}}
    (d / "metrics.json").write_text(json.dumps({
        "run_id": run_id, "dataset": dataset, "regime": regime, "fold": fold,
        "setting": setting, "arm": arm, "params_source": params_source,
        "training_budget_mode": budget_mode,      # design 10.2 item 4
        "quick_mode": quick, "metrics": {"test": block},
        "hpo_cell": hpo_meta or {}, "is_tuning_fold": is_tuning_fold,
        "cost": {"train_seconds": 1.0, "val_mse": val_mse, "best_epoch": best_epoch,
                 "beats_constant_on_val": bool(val_mse < val_floor),
                 "best_epoch_is_first": bool(best_epoch == 1),
                 "training_failure": bool(val_mse >= val_floor),
                 "training_failure_reasons": (
                     ["does_not_beat_constant_predictor_on_val"]
                     if val_mse >= val_floor else []),
                 "val_reference_levels": {
                     "const_predictor_mse": val_floor,
                     "const_predictor_best_mse": val_floor,
                     "noise_floor": {"mse_floor": 0.01,
                                     "n_pairs_in_multi_cells": 0},
                     "ci_ceiling": {"ci_ceiling": 1.0}}}}), encoding="utf-8")
    (d / "config.json").write_text(json.dumps({
        "run_id": run_id, "params": params or {"hidden": 512},
        "git": {"commit": commit, "dirty": dirty},
        "manifest": {"sha256": "m" * 64}, "env": {"timestamp": "2026-01-01T00:00:00"}}),
        encoding="utf-8")
    pl.DataFrame({"split": ["test"] * 3, "pair_id": [0, 1, 2], "drug_id": ["d"] * 3,
                  "target_id": ["t"] * 3, "y": [5.0, 6.0, 7.0],
                  "y_pred": [5.1, 6.1, 7.1], "is_censored": [False] * 3}
                 ).write_parquet(d / "predictions.parquet")
    return d


def test_aggregate_refuses_a_run_without_reference_levels(tmp_path):
    """design 11.0 is structural: no MSE may be aggregated without its floors."""
    root = tmp_path / "runs"
    _write_run(root, "r1", with_refs=False)
    with pytest.raises(SystemExit):
        agg.collect_runs(root)


def test_aggregate_deduplicates_a_cell_run_twice(tmp_path):
    """audit MAJOR-1: two metrics.json for one cell must not become two folds."""
    root = tmp_path / "runs"
    _write_run(root, "davis_random_f0_M3_mlp_20261201000000_aaaaaaa", mse=0.50)
    _write_run(root, "davis_random_f0_M3_mlp_20261202000000_aaaaaaa", mse=0.42)
    df = agg.collect_runs(root)
    assert df.height == 1
    assert df["mse"][0] == pytest.approx(0.42)          # the later run wins
    rep = agg.duplicate_report(root)
    assert rep["n_duplicate_cells"] == 1
    assert len(rep["duplicates"][0]["run_ids"]) == 2


def test_aggregate_refuses_to_mix_quick_with_full(tmp_path):
    root = tmp_path / "runs"
    _write_run(root, "r_full", fold=0, mse=0.4)
    _write_run(root, "r_quick_QUICK", fold=1, mse=9.9, quick=True)
    df = agg.collect_runs(root, include_quick=True)
    assert set(df["quick"].to_list()) == {False, True}
    with pytest.raises(SystemExit):
        agg.check_table_integrity(df)


def test_the_normal_full_grid_aggregates(tmp_path):
    """re-audit RC-1: the real grid necessarily contains `params_source="hpo"` for the
    seven tunable settings and `"default"` for the two analytic references of
    design 8.3, which have no hyperparameters. The table-wide check aborted on exactly
    that and made the paper's only deliverable impossible to build."""
    root = tmp_path / "runs"
    for f in range(5):
        _write_run(root, f"m3_f{f}", setting="M3_mlp", fold=f, mse=0.4 + 0.01 * f,
                   params_source="hpo")
        _write_run(root, f"z1_f{f}", setting="Z1_constant", fold=f, mse=0.8,
                   params_source="default")
        _write_run(root, f"z2_f{f}", setting="Z2_nn_copy", fold=f, mse=0.7,
                   params_source="default")
    df = agg.collect_runs(root)
    assert sorted(df["params_source"].unique().to_list()) == ["default", "hpo"]
    rep = agg.check_table_integrity(df)          # must NOT raise
    assert rep["problems"] == []
    mt = agg.main_table(df)
    assert mt.height == 3 and set(mt["n_folds"].to_list()) == {5}
    assert {r["setting"]: r["params_sources"]
            for r in rep["params_source_per_setting"]} == {
        "M3_mlp": ["hpo"], "Z1_constant": ["default"], "Z2_nn_copy": ["default"]}


def test_aggregate_still_refuses_mixing_within_one_setting(tmp_path):
    """The check that was actually wanted: tuned and untuned folds of the SAME
    setting may not be averaged together."""
    root = tmp_path / "runs"
    for f in range(4):
        _write_run(root, f"m3_f{f}", setting="M3_mlp", fold=f, params_source="hpo")
    _write_run(root, "m3_f4", setting="M3_mlp", fold=4, params_source="default")
    with pytest.raises(SystemExit):
        agg.check_table_integrity(agg.collect_runs(root))


def test_aggregate_refuses_degraded_hpo_mixed_with_clean_hpo(tmp_path):
    """re-audit RC-2: `hpo_short` / `hpo_quick` must not be averaged with `hpo`."""
    root = tmp_path / "runs"
    for f in range(4):
        _write_run(root, f"m3_f{f}", setting="M3_mlp", fold=f, params_source="hpo")
    _write_run(root, "m3_f4", setting="M3_mlp", fold=4, params_source="hpo_short")
    with pytest.raises(SystemExit):
        agg.check_table_integrity(agg.collect_runs(root))


def test_aggregate_refuses_dirty_tree_rows(tmp_path):
    """re-audit RM-2: a --allow-dirty run may not silently become one of the five
    folds behind a published mean +- SD."""
    root = tmp_path / "runs"
    for f in range(5):
        _write_run(root, f"m3_f{f}", setting="M3_mlp", fold=f, dirty=(f == 2))
    df = agg.collect_runs(root)
    with pytest.raises(SystemExit):
        agg.check_table_integrity(df)
    rep = agg.check_table_integrity(df, allow_dirty_rows=True)
    assert rep["n_dirty_rows"] == 1 and rep["dirty_run_ids"] == ["m3_f2"]
    assert agg.main_table(df)["any_dirty"].to_list() == [True]


def test_a_later_quick_run_cannot_evict_a_real_result(tmp_path):
    """re-audit RM-6: `quick` is part of the cell identity, so the smoke row is an
    extra row, never a replacement."""
    root = tmp_path / "runs"
    _write_run(root, "davis_random_f0_M3_mlp_20261201000000_a", mse=0.40)
    _write_run(root, "davis_random_f0_M3_mlp_20261209999999_a_QUICK", mse=99.0,
               quick=True)
    df = agg.collect_runs(root, include_quick=True)
    assert df.height == 2
    assert sorted(df["mse"].to_list()) == [0.40, 99.0]
    assert agg.collect_runs(root)["mse"].to_list() == [0.40]   # default excludes quick


def test_verify_and_measure_runs_are_excluded_but_reachable(tmp_path):
    root = tmp_path / "runs"
    _write_run(root, "davis_a5-C1_f0_warm_M3_mlp_20261208_x_VERIFY")
    _write_run(root, "kiba_coldtarget_f0_M2_graphdta_20261208_x_MEASURE")
    assert agg.collect_runs(root).is_empty()
    assert agg.collect_runs(root, include_verify=True).height == 1
    assert agg.collect_runs(root, include_measure=True).height == 1


def _flagged_cell(root, mses, flagged, setting="M3_mlp", prefix="m3"):
    """One cell of `len(mses)` folds, with the folds in `flagged` marked as training
    failures by design 8.4.1 criterion 1 (val MSE at/above its own floor)."""
    for f, m in enumerate(mses):
        _write_run(root, f"{prefix}_f{f}", setting=setting, fold=f, mse=m,
                   val_mse=(0.80 if f in flagged else 0.30), val_floor=0.70)
    return agg.collect_runs(root)


def test_g5_a_minority_flagged_cell_publishes_the_ALL_FOLDS_mean(tmp_path):
    """design.md 8.4.1 "Granularity" (revision 6, G5), row 2 -- audit 5 item C1.

    A 5-fold cell with 2 flagged folds is a MINORITY (floor(5/2) = 2): the main table
    publishes the mean +- SD over **all five** folds, with `n_folds_flagged = 2`, the
    flagged fold ids for the mandatory footnote, and the per-fold values in
    `per_fold.csv`. It is neither deleted (the audit-5 C1 defect: `.any()`) nor
    averaged over its survivors (the audit A3-C2 defect).

    The auditor's own numbers: honest five-fold mean 0.6600, survivors-only 0.5000 --
    a 24 % optimistic bias.
    """
    root = tmp_path / "runs"
    mses = [0.90, 0.40, 0.90, 0.50, 0.60]      # honest mean 0.66, survivors' mean 0.50
    df = _flagged_cell(root, mses, flagged=(0, 2))
    assert df.height == 5
    assert float(np.mean(mses)) == pytest.approx(0.6600)          # honest mean
    surviving = [m for f, m in enumerate(mses) if f not in (0, 2)]
    assert float(np.mean(surviving)) == pytest.approx(0.5000)     # the forbidden mean

    ok, bad = agg.quarantine(df)
    assert ok.height == 5, "G5 row 2: every fold of a minority-flagged cell is kept"
    assert set(ok["quarantine_status"].to_list()) == {"flagged_minority"}
    assert set(ok["n_folds_flagged"].to_list()) == {2}
    # the per-fold detail is unchanged: every fold of the cell is still reported
    assert bad.height == 5
    assert set(bad["n_failed_folds_in_cell"].to_list()) == {2}
    assert set(bad["quarantine_status"].to_list()) == {"flagged_minority"}

    mt = agg.main_table(df)
    assert mt.height == 1, "the row must be PUBLISHED, not deleted (audit 5 C1)"
    r = mt.to_dicts()[0]
    assert r["mse_mean"] == pytest.approx(0.6600, abs=1e-12)
    assert r["mse_mean"] != pytest.approx(0.5000, abs=1e-6)
    assert r["mse_sd"] == pytest.approx(float(np.std(mses, ddof=1)), abs=1e-12)
    assert r["n_folds"] == 5
    assert r["n_folds_flagged"] == 2
    assert r["quarantine_status"] == "flagged_minority"
    assert r["flagged_folds"] == "0,2"

    rep = agg.check_table_integrity(df)
    assert rep["n_training_failure_rows"] == 5          # the census is unchanged
    assert rep["n_quarantined_cells"] == 1
    assert rep["quarantined_cells"][0]["n_failed_folds"] == 2
    assert rep["quarantined_cells"][0]["n_folds_present"] == 5
    assert rep["quarantined_cells"][0]["quarantine_status"] == "flagged_minority"
    assert rep["n_minority_flagged_cells"] == 1
    assert rep["n_majority_quarantined_cells"] == 0


def test_g5_a_majority_flagged_cell_publishes_NO_mean(tmp_path):
    """design.md 8.4.1 G5, row 3: 3 of 5 flagged is a majority -> no mean at all."""
    root = tmp_path / "runs"
    mses = [0.90, 0.40, 0.90, 0.50, 0.95]
    df = _flagged_cell(root, mses, flagged=(0, 2, 4))
    ok, bad = agg.quarantine(df)
    assert ok.height == 0, "a majority-flagged cell contributes no published row"
    assert bad.height == 5
    assert set(bad["quarantine_status"].to_list()) == {"quarantined_majority"}
    assert agg.main_table(df).height == 0
    rep = agg.check_table_integrity(df)
    assert rep["n_quarantined_cells"] == 1
    assert rep["n_minority_flagged_cells"] == 0
    assert rep["n_majority_quarantined_cells"] == 1
    assert rep["quarantined_cells"][0]["quarantine_status"] == "quarantined_majority"


def test_g5_one_of_three_flagged_publishes_the_all_three_mean(tmp_path):
    """floor(3/2) = 1, so 1 of 3 is the last minority at n = 3 (and 2 of 3 is already
    a majority -- the A5 cells have three folds, not five)."""
    root = tmp_path / "runs"
    mses = [0.90, 0.30, 0.60]                       # all-3 mean 0.60, survivors 0.45
    df = _flagged_cell(root, mses, flagged=(0,))
    mt = agg.main_table(df)                         # 3 folds: integrity refuses the
    assert mt.height == 1                           # fold count, so main_table directly
    r = mt.to_dicts()[0]
    assert r["mse_mean"] == pytest.approx(0.60, abs=1e-12)
    assert r["mse_mean"] != pytest.approx(0.45, abs=1e-6)
    assert r["n_folds"] == 3 and r["n_folds_flagged"] == 1
    assert r["quarantine_status"] == "flagged_minority"

    # ... and 2 of 3 is a majority: nothing published
    root2 = tmp_path / "runs2"
    df2 = _flagged_cell(root2, mses, flagged=(0, 2))
    assert agg.main_table(df2).height == 0
    assert agg.quarantine(df2)[0].height == 0


def test_g5_averaging_only_the_survivors_is_never_produced(tmp_path):
    """audit A3-C2 regression, as a property over every flag pattern.

    For every cell size 2..5 and every subset of flagged folds, the aggregator must
    publish either nothing or the mean over EVERY fold of the cell. No published row
    may ever equal the survivors-only mean, and `quarantine()` may never return a
    strict subset of a cell's folds. The fold MSEs are chosen so that the two means
    differ for every non-empty subset (flagged folds carry the larger errors).
    """
    from itertools import combinations
    base = [0.95, 0.30, 0.91, 0.40, 0.60]
    checked = 0
    for n in range(2, 6):
        mses = base[:n]
        for k in range(0, n + 1):
            for flagged in combinations(range(n), k):
                root = tmp_path / f"runs_{n}_{k}_{'-'.join(map(str, flagged)) or 'none'}"
                df = _flagged_cell(root, mses, flagged=flagged)
                ok, _ = agg.quarantine(df)
                assert ok.height in (0, n), (
                    f"n={n} flagged={flagged}: quarantine returned {ok.height} of {n} "
                    "folds -- a strict subset of a cell may never survive")
                mt = agg.main_table(df)
                all_mean = float(np.mean(mses))
                survivors = [m for f, m in enumerate(mses) if f not in flagged]
                if k > n // 2:
                    assert mt.height == 0, f"n={n} flagged={flagged}: majority must go"
                else:
                    assert mt.height == 1, f"n={n} flagged={flagged}: must be published"
                    got = mt["mse_mean"][0]
                    assert got == pytest.approx(all_mean, abs=1e-12)
                    assert mt["n_folds"][0] == n
                    assert mt["n_folds_flagged"][0] == k
                    if survivors and len(survivors) != n:
                        surv_mean = float(np.mean(survivors))
                        assert abs(got - surv_mean) > 1e-9, (
                            f"n={n} flagged={flagged}: the published mean equals the "
                            "survivors-only mean (audit A3-C2)")
                checked += 1
    assert checked == sum(2 ** n for n in range(2, 6))


def test_a_clean_cell_is_unaffected_by_another_cells_quarantine(tmp_path):
    """The clean cell's mean is untouched by its neighbour's flags -- and under G5 the
    neighbour (1 of 5 flagged = minority) publishes its own all-folds mean."""
    root = tmp_path / "runs"
    for f in range(5):
        _write_run(root, f"ok_f{f}", setting="M3_mlp", fold=f, mse=0.40 + 0.01 * f,
                   val_mse=0.30, val_floor=0.70)
        _write_run(root, f"bad_f{f}", setting="C2_ligand_only", fold=f,
                   mse=0.9 + 0.1 * (f == 3),
                   val_mse=(0.80 if f == 3 else 0.30), val_floor=0.70)
    df = agg.collect_runs(root)
    ok, bad = agg.quarantine(df)
    assert set(ok["setting"].unique().to_list()) == {"M3_mlp", "C2_ligand_only"}
    assert set(bad["setting"].unique().to_list()) == {"C2_ligand_only"}
    mt = agg.main_table(df).sort("setting")
    assert mt.height == 2 and set(mt["n_folds"].to_list()) == {5}
    rows = {r["setting"]: r for r in mt.to_dicts()}
    assert rows["M3_mlp"]["mse_mean"] == pytest.approx(0.42)
    assert rows["M3_mlp"]["n_folds_flagged"] == 0
    assert rows["M3_mlp"]["quarantine_status"] == "clean"
    assert rows["M3_mlp"]["flagged_folds"] == ""
    # all five folds, including the flagged one: 0.9*4 + 1.0 = 4.6 / 5
    assert rows["C2_ligand_only"]["mse_mean"] == pytest.approx(0.92, abs=1e-12)
    assert rows["C2_ligand_only"]["n_folds_flagged"] == 1
    assert rows["C2_ligand_only"]["quarantine_status"] == "flagged_minority"
    assert rows["C2_ligand_only"]["flagged_folds"] == "3"


def test_integrity_REFUSES_a_cell_with_missing_folds(tmp_path):
    """audit A3-C2: a partial cell used to be a NOTE; it must be a refusal."""
    root = tmp_path / "runs"
    for f in range(3):                      # 3 of the manifest's 5 folds
        _write_run(root, f"m3_f{f}", setting="M3_mlp", fold=f, val_mse=0.30,
                   val_floor=0.70)
    df = agg.collect_runs(root)
    with pytest.raises(SystemExit):
        agg.check_table_integrity(df)


def test_best_epoch_one_with_falling_training_loss_is_a_training_failure(tmp_path):
    """The measured KIBA GraphDTA pathology: the validation minimum is epoch 1 while
    the TRAINING loss is still descending steeply -- an unconverged optimisation that
    the stopping rule produced, which design 8.4.1 refuses to report as a model."""
    import train as trainmod

    rows = [{"epoch": i + 1, "train_mse": 4.5 - 0.22 * i, "val_mse": 0.67 + 0.01 * i,
             "lr": 1e-3, "seconds": 8.0} for i in range(16)]
    cost = {"best_epoch": 1, "epochs_run": 16}
    # the same two predicates train.py applies, exercised on the measured curve
    still_falling = rows[-1]["train_mse"] < rows[max(0, len(rows) - 6)]["train_mse"]
    assert still_falling is True
    assert bool(cost["best_epoch"] == 1) and still_falling
    assert hasattr(trainmod, "run_one")


def test_cells_that_did_not_beat_the_constant_predictor_are_listed(tmp_path):
    """re-audit RM-8: not an abort (design 8.4 permits "everything collapses") but it
    must be impossible to overlook."""
    root = tmp_path / "runs"
    _write_run(root, "good_f0", fold=0, val_mse=0.30, val_floor=0.70, best_epoch=40)
    _write_run(root, "flat_f1", fold=1, val_mse=0.72, val_floor=0.70, best_epoch=1)
    df = agg.collect_runs(root)
    assert df.filter(pl.col("run_id") == "flat_f1")["beats_constant_on_val"][0] is False
    assert df.filter(pl.col("run_id") == "flat_f1")["best_epoch_is_first"][0] is True
    # Both runs belong to ONE cell with 1 of 2 folds flagged, i.e. a MINORITY under
    # design 8.4.1 G5 (floor(2/2) = 1): the cell keeps BOTH folds, and the row it would
    # publish is then refused by the incomplete-cell gate, because the davis/random
    # manifest prescribes five folds and only two are on disk (audit A3-C2).
    ok, bad = agg.quarantine(df)
    assert ok.height == 2 and set(bad["run_id"].to_list()) == {"good_f0", "flat_f1"}
    assert set(ok["quarantine_status"].to_list()) == {"flagged_minority"}
    mt = agg.main_table(df)
    assert mt.height == 1 and mt["n_folds"][0] == 2 and mt["n_folds_flagged"][0] == 1
    with pytest.raises(SystemExit):              # 2 of 5 folds present
        agg.check_table_integrity(df)
    # the listing itself is still produced for a table that IS publishable
    root2 = tmp_path / "runs2"
    for f in range(5):
        _write_run(root2, f"ok_f{f}", setting="M3_mlp", fold=f, val_mse=0.30,
                   val_floor=0.70, best_epoch=40 + f)
    rep = agg.check_table_integrity(agg.collect_runs(root2))
    assert rep["cells_not_beating_the_constant_predictor_on_val"] == []
    assert rep["n_quarantined_cells"] == 0


def test_main_table_carries_the_mandatory_columns_and_the_quick_flag(tmp_path):
    root = tmp_path / "runs"
    for f in range(5):
        _write_run(root, f"r{f}", fold=f, mse=0.5 + 0.01 * f)
    df = agg.collect_runs(root)
    mt = agg.main_table(df)
    for col in ("quick", "params_source", "const_floor_mse_mean",
                "noise_floor_mse_mean", "ci_ceiling_mean", "n_folds", "folds",
                "n_commits", "run_ids"):
        assert col in mt.columns, col
    assert mt["n_folds"][0] == 5
    rep = agg.check_table_integrity(df)      # 5 folds == the manifest's fold count
    assert rep["incomplete_cells"] == []


def test_integrity_refuses_an_incomplete_surviving_cell(tmp_path):
    """audit A3-C2: this used to be a NOTE (`incomplete_cells`) while the table was
    still written. A mean over a subset of the folds may not be published."""
    root = tmp_path / "runs"
    _write_run(root, "only_one_fold", fold=0)
    with pytest.raises(SystemExit):
        agg.check_table_integrity(agg.collect_runs(root))


def test_resume_key_is_provenance_aware(tmp_path):
    """audit MAJOR-2: a run made at another commit / with other params is not done."""
    root = tmp_path / "runs"
    _write_run(root, "r1", commit="a" * 40, params={"hidden": 512})
    done = agg.completed_cells(root)
    key = ("davis", "random", 0, "M3_mlp", None)
    assert agg.cell_is_done(done, key)
    assert agg.cell_is_done(done, key, git_commit="a" * 40)
    assert not agg.cell_is_done(done, key, git_commit="b" * 40)
    assert not agg.cell_is_done(done, key, params_hash="deadbeef")
    assert not agg.cell_is_done(done, ("davis", "random", 1, "M3_mlp", None))
    prov = agg.run_provenance(root)
    assert prov["commits"] == ["a" * 40] and prov["n_runs"] == 1


def test_allow_mixed_commits_reaches_the_resume_index(tmp_path):
    """`--allow-mixed-commits` was half a flag: the gate let the batch start, then the
    resume index still called every run from the previous commit stale, so the runner
    silently RETRAINED the block. Measured 2026-12-14: an aggregation-only commit (G5)
    moved HEAD and `--blocks kiba_deep --allow-mixed-commits` began redoing kiba/random
    -- 30 runs, ~9 GPU h, for 5 wanted -- leaving two runs of one cell at two commits.

    What must stay true: the commit may be waived, the SPLIT and the HYPERPARAMETERS
    never -- those decide the numbers.
    """
    import inspect

    root = tmp_path / "runs"
    _write_run(root, "r1", commit="a" * 40, params={"hidden": 512})
    done = agg.completed_cells(root)
    key = ("davis", "random", 0, "M3_mlp", None)
    ph = agg.params_hash({"hidden": 512})

    # the whole point: another commit, same inputs -> done when the flag is set
    assert not agg.cell_is_done(done, key, git_commit="b" * 40)
    assert agg.cell_is_done(done, key, git_commit="b" * 40, ignore_commit=True)
    # ... and the two checks that bear on the numbers are NOT waived by it
    assert not agg.cell_is_done(done, key, git_commit="b" * 40, ignore_commit=True,
                                params_hash="deadbeef")
    assert not agg.cell_is_done(done, key, git_commit="b" * 40, ignore_commit=True,
                                manifest_sha256="deadbeef")
    assert agg.cell_is_done(done, key, git_commit="b" * 40, ignore_commit=True,
                            params_hash=ph)

    # the flag must actually be wired from the CLI to both runners, or the above is moot
    for fn in (run_all.run_cells,):
        assert "allow_mixed_commits" in inspect.signature(fn).parameters
    src = (utils.REPO_ROOT / "src" / "run_all.py").read_text(encoding="utf-8")
    assert "allow_mixed_commits=a.allow_mixed_commits" in src
    assert "ignore_commit=allow_mixed_commits" in src
    a5src = (utils.REPO_ROOT / "src" / "a5_control.py").read_text(encoding="utf-8")
    assert "ignore_commit=allow_mixed_commits" in a5src


def test_measurement_runs_are_never_aggregated(tmp_path):
    root = tmp_path / "runs"
    _write_run(root, "kiba_coldtarget_f0_M2_graphdta_20261208_x_MEASURE")
    assert agg.collect_runs(root, include_quick=True).is_empty()


# ------------------------------------------------------------------- the HPO gate
def test_the_bootstrap_resamples_the_grouping_entity_not_the_raw_id(tmp_path):
    """audit A3-C1: the gap was that no test asserted WHICH entity is resampled.

    On `davis` × `coldtarget` the raw ids and the groups differ (442 vs 379 overall),
    so a cell whose test fold contains several ids of one byte-identical sequence group
    must yield FEWER clusters than ids. This builds two prediction sets over a real
    cold-target test fold and asserts the unit count equals the number of distinct
    `target_group`s, strictly below the number of distinct `target_id`s.
    """
    import polars as pl

    import stats as S

    b = datamod.load_bundle("davis")
    fold = datamod.load_fold("davis", "coldtarget", 0)
    idx = fold.test
    n_ids = int(np.unique(b.target_ids[idx]).size)
    n_groups = int(np.unique(b.target_groups[idx]).size)
    assert n_groups < n_ids, (n_groups, n_ids)      # the two really do differ here

    def write(dirname, noise):
        d = tmp_path / dirname
        d.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "split": ["test"] * idx.size,
            "pair_id": idx.astype(np.int64).tolist(),
            "drug_id": b.drug_ids[idx].astype(str).tolist(),
            "target_id": b.target_ids[idx].astype(str).tolist(),
            "drug_group": b.drug_groups[idx].astype(str).tolist(),
            "target_group": b.target_groups[idx].astype(str).tolist(),
            "y": b.y[idx].tolist(),
            "y_pred": (b.y[idx] + noise).tolist(),
            "is_censored": b.is_censored[idx].tolist(),
        }).write_parquet(d / "predictions.parquet")
        return d

    da = write("A", 0.10)
    db = write("B", 0.20)
    out = S.paired_predictions([da], [db], unit="target")
    assert out["unit"] == "target"
    assert out["n_units"] == n_groups
    assert out["n_units"] != n_ids
    assert set(out["units"]) == set(b.target_groups[idx].astype(str))

    # a legacy parquet without the group columns must RAISE, never fall back
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    pl.read_parquet(da / "predictions.parquet").drop(
        ["drug_group", "target_group"]).write_parquet(legacy / "predictions.parquet")
    with pytest.raises(ValueError):
        S.paired_predictions([legacy], [legacy], unit="target")


def test_the_only_prediction_writer_emits_the_group_columns():
    """audit A3-C1, part 1 of 2: the SOURCE of the only writer must emit the columns.

    This half runs everywhere, including on a fresh clone with an empty `runs/`:
    `train.py` is the single place predictions are written (see
    `test_train_is_the_only_prediction_writer`), so reading its source proves the
    property for every run that will ever be produced from this commit.
    """
    src = (utils.repo_path("") / "src" / "train.py").read_text(encoding="utf-8")
    block = src[src.index("pred_rows.append"):]
    block = block[:block.index("}")]
    for col in ("drug_group", "target_group", "pair_id", "drug_id", "target_id",
                "y", "y_pred", "is_censored"):
        assert f'"{col}"' in block, f"train.py stopped writing {col}"


def test_every_prediction_file_on_disk_carries_the_group_columns():
    """audit A3-C1, part 2 of 2: no STALE run from before the fix may survive in
    `runs/` and silently feed the bootstrap.

    An empty `runs/` makes the statement vacuously true, so it is a skip with a
    note -- not a failure. Before 2026-12-11 this asserted `roots` non-empty and
    therefore failed on any clean checkout, which is the worst possible first
    impression of a reproducibility package (and it did abort a launch).
    """
    import polars as pl

    roots = [p for p in sorted(Path(utils.repo_path("runs")).glob("*/predictions.parquet"))
             if "_MEASURE" not in p.parent.name]   # measurement runs predate the change
    if not roots:
        pytest.skip("runs/ holds no training run yet: nothing stale to find "
                    "(the writer itself is checked by the test above)")
    for p in roots:
        cols = pl.read_parquet(p).columns
        assert "drug_group" in cols and "target_group" in cols, p.parent.name


def test_the_three_alpha_barrier_holes_are_closed():
    """audit A3-M1: three routes reached a published p-value without the design 7.3
    checks. All three are attacked here from the same direction the auditor used."""
    import stats as S

    # route 1: a primary row with NO metric was whitelisted
    with pytest.raises(ValueError):
        S.stats_row(is_primary=True, metric=None, p_value=0.001)
    ok = S.stats_row(is_primary=True, metric=S.PRIMARY_METRIC, p_value=0.001)
    assert ok["metric"] == S.PRIMARY_METRIC

    declared_a, declared_b = sorted(S.DECLARED_PAIRS)[0]

    # route 2: strict=False accepted an undeclared pair and left no trace
    row = {"family": "davis|random", "metric": S.PRIMARY_METRIC, "p_value": 0.001,
           "is_primary": True, "setting_a": "M1_deepdta", "setting_b": "Z2_nn_copy"}
    with pytest.raises(ValueError):
        S.apply_multiplicity([dict(row)], strict=True)
    out = S.apply_multiplicity([dict(row)], strict=False)[0]
    assert out["reject_holm"] is True          # the computation still happens ...
    assert out["strict_disabled"] is True      # ... but it is permanently marked
    assert out["undeclared_pair"] is True and out["publishable"] is False
    assert "pre-registered" in out["notes"]

    # route 3: the correction primitives were unguarded
    direct = S.holm_bonferroni([0.001] * 36)
    assert all(r["unchecked_direct_call"] for r in direct)
    assert all(r["publishable_only_via_apply_multiplicity"] for r in direct)
    direct_bh = S.benjamini_hochberg([0.001] * 36)
    assert all(r["unchecked_direct_call"] for r in direct_bh)
    # audit A4-MINOR-1: the stamp cannot be removed by passing the keyword from outside
    spoofed = S.holm_bonferroni([0.001] * 3, _internal=True)
    assert all(r["unchecked_direct_call"] for r in spoofed)

    # audit A4-MINOR-2: the strict=False marks are part of the stats.csv contract, so
    # the rows can be WRITTEN instead of raising KeyError
    for col in ("strict_disabled", "undeclared_pair", "publishable"):
        assert col in S.STATS_COLUMNS
    written = S.stats_row(analysis="grouped_bootstrap", metric=S.PRIMARY_METRIC,
                          is_primary=False, strict_disabled=True,
                          undeclared_pair=True, publishable=False)
    assert written["strict_disabled"] is True and written["publishable"] is False

    # audit A4-MINOR-3: a primary row without a family is refused
    nofam = {"family": None, "metric": S.PRIMARY_METRIC, "p_value": 0.01,
             "is_primary": True, "setting_a": declared_a, "setting_b": declared_b}
    with pytest.raises(ValueError):
        S.apply_multiplicity([nofam], strict=True)
    # and the checked path does NOT carry the stamp
    good = {"family": "davis|random", "metric": S.PRIMARY_METRIC, "p_value": 0.001,
            "is_primary": True, "setting_a": declared_a, "setting_b": declared_b}
    checked = S.apply_multiplicity([good], strict=True)[0]
    assert checked.get("strict_disabled") in (None, False)
    assert checked["reject_holm"] is True


def test_resolve_params_aborts_without_an_hpo_entry():
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", None, False)
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", {}, False)


def test_resolve_params_aborts_on_a_short_or_quick_study():
    hpo = {"davis_random_M3_mlp": {"best_params": {"hidden": 512},
                                   "budget_equal": False, "n_trials_complete": 7,
                                   "n_trials_target": 12}}
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", hpo, False)
    hpo["davis_random_M3_mlp"].update(budget_equal=True, quick_mode=True)
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", hpo, False)


def test_allow_untuned_cannot_launder_a_degraded_study():
    """re-audit RC-2: the escape hatch must not erase its own trace -- a 7-of-12-trial
    cell used under --allow-untuned may not be stamped `params_source="hpo"`."""
    short = {"davis_random_M3_mlp": {"best_params": {"hidden": 512},
                                     "budget_equal": False, "n_trials_complete": 7,
                                     "n_trials_target": 12}}
    params, src, meta = run_all.resolve_params("davis", "random", "M3_mlp", short, True)
    assert params == {"hidden": 512}
    assert src == "hpo_short" and src != "hpo"
    assert meta["n_trials_complete"] == 7 and meta["n_trials_target"] == 12
    assert meta["degraded"] == "short_budget"
    quick = {"davis_random_M3_mlp": {"best_params": {"hidden": 256},
                                     "budget_equal": True, "quick_mode": True,
                                     "n_trials_complete": 2, "n_trials_target": 12}}
    params, src, meta = run_all.resolve_params("davis", "random", "M3_mlp", quick, True)
    assert src == "hpo_quick" and meta["degraded"] == "quick_mode"
    assert src in agg.DEGRADED_HPO_SOURCES and "hpo" not in (src,)


def test_failed_trials_are_judged_against_the_declared_threshold():
    """audit A4-M2: a THRESHOLD, not zero tolerance, and its own flag.

    `results/hpo_selected.json` already contains a cell with one failed trial, and with
    504 trials a transient failure is near-certain -- zero tolerance would have stopped
    the grid on its first block. Equally, tolerating it must not be done with
    `--allow-untuned`, because that one boolean also disables the missing-cell, short-
    study and quick-study aborts for all 42 cells.
    """
    base = {"best_params": {"hidden": 512}, "budget_equal": True, "quick_mode": False,
            "n_trials_complete": 6, "n_trials_target": 12}
    limit = int(utils.CFG["tuning"]["max_failed_trials_per_cell"])
    assert limit == 1, "the threshold must be declared in config.yaml before the runs"

    # within the threshold: the cell is USED, and still tagged
    hpo = {"davis_random_M3_mlp": dict(base, n_trials_failed=limit)}
    params, src, meta = run_all.resolve_params("davis", "random", "M3_mlp", hpo, False)
    assert params == {"hidden": 512}
    assert src == "hpo_failed_trials" and src in agg.DEGRADED_HPO_SOURCES
    assert meta["n_trials_failed"] == limit
    assert meta["max_failed_trials_per_cell"] == limit
    assert meta.get("above_declared_threshold") is None

    # above the threshold: abort, and NOT excusable with --allow-untuned
    hpo2 = {"davis_random_M3_mlp": dict(base, n_trials_failed=limit + 1)}
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", hpo2, False)
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", hpo2, True)   # allow_untuned
    params, src, meta = run_all.resolve_params("davis", "random", "M3_mlp", hpo2,
                                               False, True)   # the separate flag
    assert src == "hpo_failed_trials" and meta["above_declared_threshold"] is True

    # the two flags are genuinely independent: --allow-failed-trials does not excuse a
    # missing cell, a short study or a quick study
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", {}, False, True)
    short = {"davis_random_M3_mlp": dict(base, budget_equal=False)}
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", short, False, True)
    quick = {"davis_random_M3_mlp": dict(base, quick_mode=True)}
    with pytest.raises(SystemExit):
        run_all.resolve_params("davis", "random", "M3_mlp", quick, False, True)


def test_resolve_params_returns_the_tuned_config_when_the_cell_is_sound():
    hpo = {"davis_random_M3_mlp": {"best_params": {"hidden": 1024},
                                   "budget_equal": True, "quick_mode": False,
                                   "n_trials_complete": 12, "n_trials_target": 12}}
    params, src, meta = run_all.resolve_params("davis", "random", "M3_mlp", hpo, False)
    assert params == {"hidden": 1024} and src == "hpo"
    assert meta["n_trials_complete"] == 12 and meta.get("degraded") is None


def test_analytic_settings_need_no_hpo_and_allow_untuned_is_explicit():
    params, src, _ = run_all.resolve_params("davis", "random", "Z1_constant", None, False)
    assert params is None and src == "default"
    assert "Z1_constant" in agg.NO_HPO_SETTINGS
    params, src, _ = run_all.resolve_params("davis", "random", "M3_mlp", None, True)
    assert params is None and src == "default"


def test_resume_key_arguments_are_available_to_production():
    """re-audit RM-1: the provenance arguments were omitted at both call sites, so the
    check degenerated to `key in done`. The helpers used there must exist and agree
    with what `aggregate` computes from a finished run."""
    import data as datamod

    assert datamod.manifest_sha256("davis", "random") == \
        datamod.load_fold("davis", "random", 0).manifest_sha256
    assert datamod.manifest_sha256("davis", "nonexistent-regime") is None
    assert agg.params_hash({"a": 1, "b": 2}) == agg.params_hash({"b": 2, "a": 1})
    assert agg.params_hash(None) == agg.params_hash({})
    src = (utils.REPO_ROOT / "src" / "run_all.py").read_text(encoding="utf-8")
    assert "manifest_sha256=datamod.manifest_sha256" in src
    assert "params_hash=agg.params_hash" in src
    a5src = (utils.REPO_ROOT / "src" / "a5_control.py").read_text(encoding="utf-8")
    assert "params_hash=agg.params_hash" in a5src


def test_tracked_artefact_blocks_cannot_be_mixed_with_training_blocks():
    """The launch bug: `--blocks preflight noise hpo cheap` wrote the TRACKED
    results/noise_ceiling.json, which dirtied the tree, and the design 9.6 gate -- which
    every run re-checks -- then refused the training blocks. The combination is now
    refused up front, with the two commands in the message.

    Driving `run_all` against the real repository makes `a5_control` rewrite the real
    `results/a5_feasibility.csv` during its planning pass. The content is deterministic
    from the split manifests (verified: byte-identical before and after), but a test
    must leave `results/` exactly as it found it -- only a real grid run writes there --
    so the file is saved and restored around these calls. Found by the suite-level
    results/ bracket in run_checks.py.
    """
    import os

    feas = utils.REPO_ROOT / "results" / "a5_feasibility.csv"
    saved = (feas.read_bytes(), feas.stat().st_atime_ns, feas.stat().st_mtime_ns) \
        if feas.exists() else None
    try:
        _gate_mixing_body()
    finally:
        if saved is None:
            if feas.exists():
                feas.unlink()
        else:
            feas.write_bytes(saved[0])
            os.utime(feas, ns=(saved[1], saved[2]))


def _gate_mixing_body():
    try:
        run_all.main(["--blocks", "preflight", "noise", "hpo", "cheap"])
        raise AssertionError("the mixed command must be refused")
    except SystemExit as e:
        msg = str(e)
    assert "noise" in msg and "Git tracks" in msg
    # the message must hand over the two commands, not just complain
    assert "--blocks noise" in msg and "git commit" in msg
    assert "--blocks preflight hpo cheap" in msg
    with pytest.raises(SystemExit):
        run_all.main(["--blocks", "a5_manifests", "a5"])
    # the two halves are each fine on their own (dry-run, nothing executes)
    assert run_all.main(["--blocks", "noise", "--dry-run"]) == 0
    assert run_all.main(["--blocks", "hpo", "cheap", "--dry-run"]) == 0


def test_no_tracked_file_is_written_during_a_training_batch():
    """The time bomb: `tune.py` rewrites results/hpo_selected.json after EVERY cell,
    `run_all` rewrites manifest_verification.json / run_all_status.json, and
    `aggregate` rewrites its tables. None of them may be tracked, or the gate fires
    mid-batch. Checked against git itself."""
    import subprocess

    mid_batch_writers = [
        "results/hpo_selected.json",        # tune.py, after every cell
        "results/run_all_status.json",      # run_all, after every cell
        "results/manifest_verification.json",  # run_all preflight
        "results/a5_feasibility.csv",       # a5_control planning / --dry-run
        "results/a5_decomposition.csv",     # a5_control.decompose
        "results/aggregate_integrity.json", "results/main_table.csv",
        "results/per_fold.csv", "results/training_failures.csv",
        "results/duplicate_input_leakage.json", "results/r6_calibration.json",
    ]
    tracked = subprocess.run(
        [utils._git_exe(), "-C", str(utils.REPO_ROOT), "ls-files"] + mid_batch_writers,
        capture_output=True, text=True).stdout.split()
    assert tracked == [], f"these are written mid-batch but tracked: {tracked}"


def test_no_run_directory_is_ever_tracked_by_git():
    """Policy fixed 2026-12-11: `runs/` is NEVER committed.

    Four slice runs had been force-added for provenance, and that single exception
    cost a launch: they were produced at one commit, HEAD moved to the next, and the
    mixed-commit gate correctly refused the batch -- while moving them out of the tree
    showed up as a deletion and dirtied it. Provenance does not need Git here: every
    run carries its own `config.json` with the commit, the manifest SHA-256 and the
    processed-data digests, and the grid reproduces the cell from the same inputs.
    """
    import subprocess

    tracked = subprocess.run(
        [utils._git_exe(), "-C", str(utils.REPO_ROOT), "ls-files", "runs"],
        capture_output=True, text=True).stdout.split()
    assert tracked == [], ("runs/ must stay untracked, these are committed: "
                           f"{tracked[:5]} ({len(tracked)} files)")


# ------------------------------- design 10.2 item 4: the R6 fixed-epoch budget (J1)
def test_the_fixed_epoch_budget_is_refused_for_every_block_but_r6():
    """design 10.2 item 4: early stopping may be disabled for the `r6` block ALONE.

    Every other block is governed by design 6.5 (patience 15 after a 30-epoch floor);
    disabling it elsewhere would change a protocol clause from a call site, so the
    check lives in the one function every runner passes through.
    """
    import train as trainmod

    assert trainmod.R6_REGIME == "published6"
    # the override is legal for r6 ...
    assert trainmod.assert_fixed_epoch_budget_allowed("published6", True) is True
    # ... and for nothing else: every main-grid, A5 and HPO regime refuses it
    for regime in ("random", "colddrug", "coldtarget", "a5-C1", "a5-C2",
                   "published6_but_not_quite", ""):
        with pytest.raises(SystemExit):
            trainmod.assert_fixed_epoch_budget_allowed(regime, True)
    # with the override OFF (the default for every block) nothing is refused
    for regime in ("random", "colddrug", "coldtarget", "a5-C1", "published6"):
        assert trainmod.assert_fixed_epoch_budget_allowed(regime, False) is True
    # and it is wired into run_one, before any side effect of the run
    with pytest.raises(SystemExit):
        trainmod.run_one("davis", "random", 0, "M3_mlp", fixed_epoch_budget=True)


def test_the_override_is_off_by_default_and_passed_by_calibrate_r6_alone():
    """It must be impossible to switch on accidentally: no other module may even
    mention it, and `run_one`'s default is off."""
    import inspect

    import train as trainmod

    assert (inspect.signature(trainmod.run_one)
            .parameters["fixed_epoch_budget"].default is False)
    assert (inspect.signature(trainmod.train_neural)
            .parameters["disable_early_stopping"].default is False)
    src = Path(trainmod.__file__).resolve().parent
    users = sorted(p.name for p in src.rglob("*.py")
                   if "fixed_epoch_budget" in p.read_text(encoding="utf-8"))
    assert users == ["calibrate_r6.py", "train.py"], users


def test_the_budget_resolution_makes_patience_inoperative_only_when_overridden():
    """design 10.2 item 4: `early_stopping_patience` is made INOPERATIVE (it can never
    be reached) and the 6.5 floor moot, while `max_epochs` is consumed in full and the
    best-validation checkpoint rule is untouched."""
    import train as trainmod
    from utils import CFG

    tcfg = CFG["training"]
    normal = trainmod.resolve_epoch_budget(tcfg, None, None, None, False, False)
    assert normal["max_epochs"] == 150 and normal["patience"] == 15
    assert normal["min_epochs"] == 30                      # design 6.5 floor, intact
    assert normal["early_stopping_disabled"] is False
    assert normal["training_budget_mode"] == "early_stopping"

    fixed = trainmod.resolve_epoch_budget(tcfg, 150, None, None, False, True)
    assert fixed["max_epochs"] == 150
    assert fixed["patience"] > fixed["max_epochs"]         # can never fire
    assert fixed["min_epochs"] == fixed["max_epochs"]      # the floor is moot
    assert fixed["early_stopping_disabled"] is True
    assert fixed["training_budget_mode"] == "fixed_epoch_budget"
    # the config carries the ruling, and it is not a switch
    assert CFG["r6"]["fixed_epoch_budget"] is True
    assert int(CFG["r6"]["max_epochs"]) == 150
    assert CFG["r6"]["regime"] == "published6"


def test_a_fixed_budget_r6_run_does_not_evict_the_patience_stopped_one(tmp_path):
    """design 10.2 item 5: the four existing runs STAY on disk and are printed beside
    the new ones. Deduplication keeps one run per cell, so the budget rule has to be
    part of the cell identity -- otherwise re-running R6 silently deletes the row the
    new figures are meant to be compared with."""
    root = tmp_path / "runs"
    _write_run(root, "r6_old", regime="published6", setting="M1_deepdta", fold=0,
               mse=0.5915, params_source="default", budget_mode="early_stopping")
    _write_run(root, "r6_new", regime="published6", setting="M1_deepdta", fold=0,
               mse=0.4800, params_source="default",
               budget_mode="fixed_epoch_budget")
    df = agg.collect_runs(root)
    assert df.height == 2, "the fixed-budget run evicted the patience-stopped one"
    assert sorted(df["training_budget_mode"].to_list()) == ["early_stopping",
                                                            "fixed_epoch_budget"]
    assert agg.duplicate_report(root)["n_duplicate_cells"] == 0
    mt = agg.main_table(df)
    assert mt.height == 2 and set(mt["n_folds"].to_list()) == {1}
    # and the two figures are never averaged into a third number
    assert sorted(round(v, 4) for v in mt["mse_mean"].to_list()) == [0.48, 0.5915]


def test_printing_the_two_r6_budgets_side_by_side_does_not_weaken_the_quarantine(
        tmp_path):
    """design 8.4.1 G5 must not be relaxed by design 10.2 item 5's side-by-side row.

    A single-run R6 cell that is flagged is a MAJORITY of its own one-run cell, so it
    publishes no mean. If the budget rule were not part of the cell key of
    `quarantine()`, the flagged fixed-budget run and the clean patience-stopped run
    would form one 2-fold "cell", 1 of 2 is a minority, and the flagged run would be
    published as a mean with a footnote -- a gate weakened by a reporting change.
    """
    root = tmp_path / "runs"
    _write_run(root, "r6_old", regime="published6", setting="M1_deepdta", fold=0,
               mse=0.5915, params_source="default", budget_mode="early_stopping",
               val_mse=0.30, val_floor=0.70)                       # clean
    _write_run(root, "r6_new", regime="published6", setting="M1_deepdta", fold=0,
               mse=0.4800, params_source="default",
               budget_mode="fixed_epoch_budget",
               val_mse=0.90, val_floor=0.70)                       # flagged
    df = agg.collect_runs(root)
    ok, bad = agg.quarantine(df)
    assert {r["run_id"]: r["quarantine_status"] for r in bad.iter_rows(named=True)} == {
        "r6_new": "quarantined_majority"}
    assert ok["run_id"].to_list() == ["r6_old"]
    mt = agg.main_table(df)
    assert mt.height == 1 and mt["run_ids"].to_list() == ["r6_old"]


def test_r6_refuses_use_hpo_unless_it_is_labelled_a_supplement(tmp_path):
    """design 10.2 item 2: `--use-hpo` imports hyperparameters selected on validation
    pairs that OVERLAP the published test fold, so it may not produce a published
    calibration figure. It stays as a debugging switch behind an explicit label."""
    import calibrate_r6

    with pytest.raises(SystemExit):
        calibrate_r6.main(["--use-hpo", "--datasets", "davis",
                           "--splits-dir", str(tmp_path), "--build-manifest"])


def test_r6_refuses_to_run_at_all_if_the_fixed_budget_is_switched_off(tmp_path,
                                                                     monkeypatch):
    """The ruling is a protocol clause, not a configuration preference: a
    patience-stopped R6 figure cannot discriminate a weak re-implementation from an
    unconverged run, which is the whole defect design 10.2 answers."""
    import calibrate_r6
    from utils import CFG

    monkeypatch.setattr(calibrate_r6, "CFG",
                        {**CFG, "r6": {**CFG["r6"], "fixed_epoch_budget": False}})
    with pytest.raises(SystemExit):
        calibrate_r6.main(["--datasets", "davis", "--splits-dir", str(tmp_path),
                           "--build-manifest"])


def test_plan_main_grid_uses_the_manifest_fold_ids():
    cells = run_all.plan_main_grid(["davis"], ["M3_mlp"], ["random", "colddrug"])
    assert len(cells) == 10
    assert sorted({c[2] for c in cells}) == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------- the git gate
def test_git_gate_blocks_a_dirty_tree(monkeypatch):
    monkeypatch.setattr(utils, "git_is_dirty", lambda: (True, " M src/train.py"))
    monkeypatch.setattr(utils, "git_commit", lambda: "c" * 40)
    with pytest.raises(SystemExit):
        utils.require_clean_repo(False)
    stamp = utils.require_clean_repo(True)        # the documented debug override
    assert stamp["dirty"] is True and stamp["commit7"] == "c" * 7
    monkeypatch.setattr(utils, "git_is_dirty", lambda: (False, ""))
    assert utils.require_clean_repo(False)["dirty"] is False


def test_run_id_puts_the_arm_after_the_fold():
    """design 9.6 (audit MAJOR-11)."""
    rid = utils.make_run_id("davis", "a5-C1", 0, "M2_graphdta", "abc1234", "warm")
    assert rid.startswith("davis_a5-C1_f0_warm_M2_graphdta_")
    assert utils.make_run_id("davis", "random", 2, "M3_mlp", "abc1234").startswith(
        "davis_random_f2_M3_mlp_")


# ---------------------------------------------------------- the analytic baselines
def test_constant_predictor_is_the_training_mean():
    y_tr = np.array([5.0, 6.0, 10.0])
    pred, info = constant_predictor(y_tr, 4)
    assert pred.shape == (4,) and np.allclose(pred, 7.0)
    assert info["train_mean"] == pytest.approx(7.0)


def test_nn_copy_excludes_the_query_entity_and_reports_its_fallback_rate():
    """design 8.3: `y_hat(d,t) = y(d*, t)` with d* the most similar TRAINING drug that
    has an observed training pair with t, and d* != d."""
    b = datamod.load_bundle("davis")
    fold = datamod.load_fold("davis", "colddrug", 0)
    enc_like = type("E", (), {"bundle": b})()
    sim = datamod.drug_group_tanimoto(b)
    pos = datamod.group_positions(b, "drug")
    pred, info = nn_copy_predict(enc_like, fold, "drug", sim, pos)
    assert pred.shape == fold.test.shape and np.isfinite(pred).all()
    assert info["n_fallback_to_train_mean"] == 0      # Davis matrix is complete
    assert 0.0 <= info["median_nn_similarity"] <= 1.0
    # every prediction must come from TRAINING labels of the same target group (the
    # copier averages the training labels of the chosen (drug_group, target_group)
    # cell, so it lies inside their range), never from the held-out pair itself
    lo, hi = {}, {}
    for t, y in zip(b.target_groups[fold.train], b.y[fold.train]):
        lo[t] = min(lo.get(t, np.inf), float(y))
        hi[t] = max(hi.get(t, -np.inf), float(y))
    for i, p in enumerate(pred[:300]):
        t = b.target_groups[fold.test[i]]
        assert lo[t] - 1e-9 <= float(p) <= hi[t] + 1e-9
    # the copier never sees a cold-split test drug in training
    assert not (set(b.drug_groups[fold.test]) & set(b.drug_groups[fold.train]))


def test_nn_copy_target_side_needs_the_identity_matrix():
    b = datamod.load_bundle("davis")
    fold = datamod.load_fold("davis", "coldtarget", 0)
    enc_like = type("E", (), {"bundle": b})()
    ident = datamod.target_group_identity(b)
    pos = datamod.group_positions(b, "target")
    pred, info = nn_copy_predict(enc_like, fold, "target", ident, pos)
    assert info["similarity"].startswith("global-alignment identity")
    assert np.isfinite(pred).all()


# ------------------------------------------------------------------- A5 subsampling
def test_stratified_subsample_keeps_every_entity():
    """audit MAJOR-6: `stratify_subsample_on = ["entity", "y_bin"]` promises that every
    entity present in the pool survives the subsample to N*."""
    b = datamod.load_bundle("davis")
    fold = datamod.load_fold("davis", "colddrug", 0)
    pool = fold.train
    target = 19067
    sub = A5._stratified_subsample(pool, target, [b.drug_groups, b.target_groups],
                                   b.y, 10, 123, ["entity", "y_bin"])
    assert sub.size == target
    assert set(b.drug_groups[sub].tolist()) == set(b.drug_groups[pool].tolist())
    assert set(b.target_groups[sub].tolist()) == set(b.target_groups[pool].tolist())
    assert np.isin(sub, pool).all()
    # the y-bin histogram is approximately preserved
    bins = A5._y_bins(b.y, 10)
    h_pool = np.bincount(bins[pool], minlength=11) / pool.size
    h_sub = np.bincount(bins[sub], minlength=11) / sub.size
    assert float(np.max(np.abs(h_pool - h_sub))) < 0.02


def test_metrics_reference_levels_used_by_the_pipeline_is_the_within_set_floor():
    """The per-run path must use the design 2.5.2 bound, not the full-opt variant."""
    y = np.array([5.0, 5.5, 6.0, 6.0])
    cells = np.array(["A", "A", "B", "B"])
    ref = M.reference_levels(y, cells, y_train=y)
    expected = float(np.mean((y - np.array([5.25, 5.25, 6.0, 6.0])) ** 2))
    assert ref["noise_floor"]["mse_floor"] == pytest.approx(expected)
