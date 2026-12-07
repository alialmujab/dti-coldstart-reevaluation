"""
baselines.py -- the non-neural settings of design.md.

  C1a_rf_ecfp      Random Forest on ECFP4 only            (section 3, row C1; the
                   locked-scope wording taken literally -- it cannot see the target)
  C1b_rf_ecfp_aac  Random Forest on ECFP4 || AAC          (researcher decision 4:
                   the information-matched counterpart of M3; this is the baseline
                   that actually answers "does RF close the gap")
  Z1_constant      constant predictor, y_hat = mean(y_train)   (section 8.3)
  Z2_nn_copy       nearest-neighbour copier                    (section 8.3)

Tunable hyperparameters for the forests, exactly four, from the matched space of
design 6 (same four logical categories as the neural settings):
  n_estimators   capacity        {100,200,300} (+500 on Davis only)
  max_depth      regularisation  {None,16,32,64}
  max_features   feature frac.   {sqrt, log2, 0.1, 0.3}
  min_samples_leaf granularity   {1,2,5,10}
KIBA caps n_estimators at 300 (design 10/R4). RF is CPU-only with n_jobs from
config.yaml (5, "not 10, to leave cores for the GPU feeder").

R4 fallback (pre-approved, researcher decision 6): if the RandomForest raises
MemoryError on KIBA, `fit_forest` retries with HistGradientBoostingRegressor and
records `"fallback_used": true` in the returned info -- it is never silent.
"""

from __future__ import annotations

import numpy as np

from utils import CFG


# ------------------------------------------------------------------- Random Forest
def rf_search_space(trial, dataset: str) -> dict:
    extra = CFG["datasets"][dataset].get("rf_n_estimators_extra")
    n_est = [100, 200, 300] + ([int(extra)] if extra else [])
    return {
        "n_estimators": trial.suggest_categorical("n_estimators", n_est),
        "max_depth": trial.suggest_categorical("max_depth", ["None", 16, 32, 64]),
        "max_features": trial.suggest_categorical("max_features",
                                                  ["sqrt", "log2", 0.1, 0.3]),
        "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 5, 10]),
    }


def rf_default_params() -> dict:
    return {"n_estimators": 200, "max_depth": "None", "max_features": "sqrt",
            "min_samples_leaf": 2}


def fit_forest(X: np.ndarray, y: np.ndarray, params: dict, seed: int) -> tuple:
    """Fit the forest; returns (model, info). Never fails silently (R4)."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    md = params.get("max_depth", "None")
    kwargs = dict(
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=None if md in (None, "None") else int(md),
        max_features=params.get("max_features", "sqrt"),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        n_jobs=int(CFG["runtime"]["rf_n_jobs"]),
        random_state=int(seed),
        bootstrap=True,
    )
    info = {"learner": "RandomForestRegressor", "params": kwargs.copy(),
            "fallback_used": False}
    try:
        model = RandomForestRegressor(**kwargs).fit(X, y)
        return model, info
    except MemoryError as exc:
        info.update({
            "learner": "HistGradientBoostingRegressor",
            "fallback_used": True,
            "fallback_reason": repr(exc),
            "fallback_authority": "design.md 10/R4 + researcher decision 6 "
                                  "(pre-approved, must be stated in the paper)",
        })
        model = HistGradientBoostingRegressor(
            max_iter=int(params.get("n_estimators", 200)),
            max_depth=None if md in (None, "None") else int(md),
            random_state=int(seed),
        ).fit(X, y)
        return model, info


# ------------------------------------------------------------- constant predictor Z1
def constant_predictor(y_train: np.ndarray, n_test: int) -> tuple[np.ndarray, dict]:
    """design 8.3: the MSE floor. On Davis 20,931/30,056 labels sit at pKd = 5, so
    without this floor printed next to it the MSE column is uninterpretable."""
    mu = float(np.mean(y_train))
    return np.full(n_test, mu, dtype=np.float64), {"train_mean": mu}


# --------------------------------------------------------- nearest-neighbour copy Z2
def nn_copy_predict(
    enc, fold, side: str, sim: np.ndarray, pos: dict, test_idx=None
) -> tuple[np.ndarray, dict]:
    """design 8.3 -- `y_hat(d,t) = y(d*, t)` with d* the most similar TRAINING drug
    that has an observed training pair with t (and d* != d); the symmetric version
    copies across targets for the cold-target regime.

    #52 (Ong et al. 2023) showed such a copier matching a DeepDTA-class CNN under
    per-inhibitor folds, so this is a reference point, not a throw-away.

    Everything happens in ENTITY-GROUP space, because that is the unit the splits
    group on and the unit of the precomputed similarity matrices produced by
    `data_leakage.py`:
      side = 'drug'   -> copy across drug groups   (random and cold-drug regimes),
                         similarity = ECFP4 Tanimoto
      side = 'target' -> copy across target groups (cold-target regime),
                         similarity = global-alignment identity
    `sim` and `pos` come from data.drug_group_tanimoto / data.target_group_identity
    and data.group_positions; nothing is recomputed and no similarity measure is
    substituted silently.
    """
    b = enc.bundle
    tr = fold.train
    te = fold.test if test_idx is None else np.asarray(test_idx, dtype=np.int64)
    y = b.y.astype(np.float64)

    if side == "drug":
        key_all, other_all = b.drug_groups, b.target_groups
    elif side == "target":
        key_all, other_all = b.target_groups, b.drug_groups
    else:
        raise KeyError(side)

    from collections import defaultdict

    # training label lookup: other group -> {key group: mean y over its train pairs}
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for k_, o_, yy in zip(key_all[tr], other_all[tr], y[tr]):
        acc[o_][k_].append(float(yy))
    table = {o: {k: float(np.mean(v)) for k, v in d.items()} for o, d in acc.items()}

    pred = np.full(te.size, np.nan, dtype=np.float64)
    nn_sim = np.full(te.size, np.nan, dtype=np.float64)
    n_fallback = 0
    global_mean = float(np.mean(y[tr]))
    for i, (k_, o_) in enumerate(zip(key_all[te], other_all[te])):
        cand = table.get(o_)
        keys = [c for c in cand] if cand else []
        keys = [c for c in keys if c != k_]
        if not keys:
            pred[i] = global_mean          # unseen partner: fall back to the mean
            n_fallback += 1
            continue
        rows = np.fromiter((pos[c] for c in keys), dtype=np.int64, count=len(keys))
        sims = sim[pos[k_], rows]
        j = int(np.argmax(sims))
        pred[i] = cand[keys[j]]
        nn_sim[i] = float(sims[j])
    info = {
        "side": side,
        "similarity": ("ECFP4 Tanimoto over drug groups" if side == "drug"
                       else "global-alignment identity over target groups"),
        "n_train_key_groups": int(np.unique(key_all[tr]).size),
        "n_fallback_to_train_mean": int(n_fallback),
        "pct_fallback": round(100.0 * n_fallback / max(te.size, 1), 3),
        "median_nn_similarity": (float(np.nanmedian(nn_sim))
                                 if np.isfinite(nn_sim).any() else None),
    }
    return pred, info
