"""
test_splits.py -- integrity tests against the REAL on-disk artefacts.

There is no synthetic fixture and no split generation here on purpose: the split
manifests in `data/splits/` are produced once by `src/data_splits.py`
(dataset-curator) and are the single authority (design 4.4). These tests check that
the modelling code reads them correctly and that the guarantees design 4.1/4.3/5.1
depend on actually hold in the files we will train on.

Covered:
  * every manifest matches data/splits/MANIFEST.sha256
  * cold-drug / cold-target: no test entity group appears in train or validation,
    validation entities are unseen in training, the test blocks partition the dataset
    and every entity group is held out exactly once
  * A5 ctrl manifests: test entities are SEEN (by construction), the control's
    training pairs are a strict subset of the parent cold fold's training pairs, and
    the SIZE_MATCH_EXACT / ratio fields are present and propagated
  * the label stays float64 (casting KIBA to float32 would merge 62 distinct values
    into ties and change the CI denominator Z)
  * the character vocabulary is built from the training fold only
  * the AAC scaler is fitted on training rows only
  * the measured truncation percentages (Davis 13.80 %, KIBA 19.21 %)
  * the constant-predictor floors: Davis 0.800492 (all) / 1.096252 (non-censored),
    KIBA 0.700474 -- a direct end-to-end check of the evaluation path
"""

import numpy as np
import pytest

import data as datamod
import metrics as M
from models.baselines import constant_predictor
from utils import CFG

DATASETS = ["davis", "kiba"]
COLD = [("colddrug", "drug_groups"), ("coldtarget", "target_groups")]


@pytest.fixture(scope="module")
def bundles():
    return {ds: datamod.load_bundle(ds) for ds in DATASETS}


def test_manifest_checksums_verify():
    rep = datamod.verify_manifest_checksums()
    assert rep["all_ok"], rep
    assert rep["n_files_checked"] >= 20          # 10 manifests + 10 audits


def test_fold_ids_are_zero_based_and_complete():
    for ds in DATASETS:
        assert datamod.fold_ids(ds, "random") == [0, 1, 2, 3, 4]
        assert datamod.fold_ids(ds, "colddrug") == [0, 1, 2, 3, 4]
        assert datamod.fold_ids(ds, "a5-colddrug") == [0, 1, 2]
        assert datamod.fold_ids(ds, "a5-coldtarget") == [0, 1, 2]


def test_labels_are_float64_and_float32_would_lose_distinct_values(bundles):
    for ds, b in bundles.items():
        assert b.y.dtype == np.float64, f"{ds}: label must stay float64"
    k = bundles["kiba"].y
    n64 = np.unique(k).size
    n32 = np.unique(k.astype(np.float32)).size
    assert n64 == 2884 and n32 == 2822, (n64, n32)
    assert n64 - n32 == 62, "the documented float32 tie collapse changed"


@pytest.mark.parametrize("ds", DATASETS)
def test_random_split_partitions_the_dataset(ds):
    seen = set()
    for f in datamod.fold_ids(ds, "random"):
        fold = datamod.load_fold(ds, "random", f)
        tr, va, te = (set(a.tolist()) for a in (fold.train, fold.val, fold.test))
        assert not (tr & te) and not (tr & va) and not (va & te)
        assert len(tr | va | te) == fold.info["achieved"]["n_total"]
        assert not (seen & te), "test blocks must not overlap across folds"
        seen |= te
    assert len(seen) == datamod.load_bundle(ds).n_pairs


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("regime,attr", COLD)
def test_cold_splits_have_no_entity_leak(ds, regime, attr):
    b = datamod.load_bundle(ds)
    g = getattr(b, attr)
    held_out, test_pairs = [], set()
    for f in datamod.fold_ids(ds, regime):
        fold = datamod.load_fold(ds, regime, f)
        g_tr = set(g[fold.train].tolist())
        g_va = set(g[fold.val].tolist())
        g_te = set(g[fold.test].tolist())
        assert not (g_te & g_tr), f"{ds}/{regime} fold {f}: test entity in train"
        assert not (g_te & g_va), f"{ds}/{regime} fold {f}: test entity in val"
        assert not (g_va & g_tr), f"{ds}/{regime} fold {f}: val entity in train"
        assert not (set(fold.train.tolist()) & set(fold.test.tolist()))
        assert not (test_pairs & set(fold.test.tolist()))
        test_pairs |= set(fold.test.tolist())
        held_out.append(g_te)
        # the train-time assertion must agree with the above
        assert datamod.assert_fold_is_leak_free(b, fold)["all_passed"]
    counts = {e: sum(e in s for s in held_out) for e in set(g.tolist())}
    assert set(counts.values()) == {1}, "every entity group held out exactly once"


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("regime", ["a5-colddrug", "a5-coldtarget"])
def test_a5_ctrl_manifests_are_read_not_reinvented(ds, regime):
    b = datamod.load_bundle(ds)
    attr = "drug_groups" if regime.endswith("colddrug") else "target_groups"
    g = getattr(b, attr)
    for f in datamod.fold_ids(ds, regime):
        fold = datamod.load_fold(ds, regime, f)
        info = fold.info
        # the inconsistency of design 8.2 is recorded, not hidden
        assert info["SIZE_MATCH_EXACT"] is False
        ratio = float(info["train_pair_count_ratio_ctrl_over_parent"])
        assert 0.6 < ratio < 1.0
        assert ratio >= CFG["a5"]["min_acceptable_train_pair_ratio"]
        # the control's test entities are SEEN -- that is the point of the control
        assert set(g[fold.test].tolist()) <= set(g[fold.train].tolist())
        # and the control is carved out of the parent cold fold's own training pairs
        parent = datamod.load_fold(ds, info["parent"]["regime"].replace("-", ""),
                                   info["parent_cold_fold"])
        assert set(fold.train.tolist()) <= set(parent.train.tolist())
        assert int(info["parent_train_pair_count"]) == int(parent.train.size)
        # the parent cold test block is loaded, never re-derived
        assert fold.test_unseen is not None
        assert np.array_equal(np.sort(fold.test_unseen), np.sort(parent.test))
        assert not (set(g[fold.test_unseen].tolist()) & set(g[fold.train].tolist()))


def test_a5_davis_colddrug_ratio_is_the_documented_value():
    fold = datamod.load_fold("davis", "a5-colddrug", 0)
    assert int(fold.info["parent_train_pair_count"]) == 20332
    assert int(fold.info["ctrl_train_pair_count"]) == 13942
    assert float(fold.info["train_pair_count_ratio_ctrl_over_parent"]) == pytest.approx(
        0.6857, abs=1e-4)


def test_vocabulary_is_built_from_the_training_fold_only(bundles):
    """design 5.1: characters unseen in training must map to <unk>, not to their own
    embedding row. Davis contains two non-standard 'X' residues in one sequence."""
    b = bundles["davis"]
    fold = datamod.load_fold("davis", "coldtarget", 0)
    v = datamod.build_train_vocabs(b, fold.train)
    train_targets = np.unique(b.target_idx[fold.train])
    train_chars = {c for i in train_targets for c in b.sequences[i]}
    assert set(v["protein"].itos[2:]) == train_chars
    full_chars = {c for s in b.sequences for c in s}
    for c in full_chars - train_chars:
        assert c not in v["protein"].stoi
        assert v["protein"].encode(c, 4)[0] == datamod.UNK
    assert v["report"]["n_train_targets"] == len(fold.info["train_target_groups"]) or \
        v["report"]["n_train_targets"] >= len(fold.info["train_target_groups"])


def test_aac_scaler_is_fitted_on_training_rows_only(bundles):
    b = bundles["davis"]
    fold = datamod.load_fold("davis", "coldtarget", 0)
    aac = datamod.aac_matrix(b)
    sc_train = datamod.fit_aac_scaler(b, aac, fold.train)
    sc_all = datamod.TrainOnlyScaler().fit(aac[b.target_idx])
    assert not np.allclose(sc_train.mu, sc_all.mu)
    assert np.allclose(datamod.TrainOnlyScaler().fit(aac[b.target_idx[fold.train]]).mu,
                       sc_train.mu)


def test_truncation_stats_match_the_measured_values(bundles):
    d = datamod.truncation_stats(bundles["davis"])
    assert d["protein_max_len"] == 1200
    assert d["n_targets_truncated"] == 61
    assert d["pct_targets_truncated"] == pytest.approx(13.801, abs=1e-3)
    assert d["mean_residues_lost_per_truncated_target"] == pytest.approx(260.56, abs=0.01)
    assert d["pct_drugs_truncated_canonical"] == pytest.approx(0.0)
    assert d["pct_drugs_truncated_if_as_distributed"] == pytest.approx(4.412, abs=1e-3)
    k = datamod.truncation_stats(bundles["kiba"])
    assert k["protein_max_len"] == 1000
    assert k["n_targets_truncated"] == 44
    assert k["pct_targets_truncated"] == pytest.approx(19.214, abs=1e-3)


def test_constant_predictor_reproduces_the_measured_floors(bundles):
    """design 8.3: the MSE floor must be printed next to every model's MSE. If the
    evaluation path is sound these three numbers come out exactly."""
    floors = CFG["evaluation"]["constant_predictor_floor_mse"]
    for ds, key in (("davis", "davis_all"), ("kiba", "kiba_all")):
        b = bundles[ds]
        idx = np.arange(b.n_pairs)
        pred, info = constant_predictor(b.y[idx], idx.size)
        out = M.regression_metrics(b.y[idx], pred)
        assert out["mse"] == pytest.approx(floors[key], abs=1e-6), (ds, out["mse"])
        assert info["train_mean"] == pytest.approx(float(b.y.mean()))
        # a constant predictor ties every pair -> CI is exactly 0.5 (design 7.4)
        assert out["ci"] == pytest.approx(0.5)
    b = bundles["davis"]
    nc = ~b.is_censored
    pred, _ = constant_predictor(b.y[nc], int(nc.sum()))
    assert M.regression_metrics(b.y[nc], pred)["mse"] == pytest.approx(
        floors["davis_noncensored"], abs=1e-6)


def test_davis_censored_mass_is_the_standard_one(bundles):
    b = bundles["davis"]
    assert b.n_pairs == 30056
    assert int(b.is_censored.sum()) == 20931
    assert 100.0 * b.is_censored.mean() == pytest.approx(69.64, abs=0.01)


def test_precomputed_similarity_matrices_are_group_indexed(bundles):
    for ds, n_drug, n_tgt in (("davis", 68, 379), ("kiba", 2068, 229)):
        b = bundles[ds]
        t = datamod.drug_group_tanimoto(b)
        i = datamod.target_group_identity(b)
        assert t.shape == (n_drug, n_drug) and i.shape == (n_tgt, n_tgt)
        assert 0.0 <= float(i.min()) and float(i.max()) == pytest.approx(1.0)
        pos_d = datamod.group_positions(b, "drug")
        pos_t = datamod.group_positions(b, "target")
        assert len(pos_d) == n_drug and len(pos_t) == n_tgt
        assert sorted(pos_d.values()) == list(range(n_drug))
