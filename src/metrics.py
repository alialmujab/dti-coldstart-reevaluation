"""
metrics.py -- every metric of design.md section 1, with the pinned CI definition.

Implements:
  * 1.2  MSE (primary), plus RMSE / MAE (1.5)
  * 1.3  Concordance Index, ONE pinned definition (Oztuerk et al. 2018 as quoted
         verbatim from the DeepGS source in design.md 1.3):

             CI = (1/Z) * sum_{y_i > y_j} zeta(f_i - f_j)
             zeta(b) = 1 if b > 0 ; 0.5 if b == 0 ; 0 if b < 0
             Z = the number of drug-target pairs with DIFFERENT binding affinity values

         Three consequences, implemented literally and verified by the unit tests:
           (1) pairs with y_i == y_j are EXCLUDED from Z  (decisive on Davis, where
               20,931 / 30,056 pairs sit at pKd = 5);
           (2) tied predictions score exactly 0.5;
           (3) CI is computed GLOBALLY over the fold's test pairs; per-target and
               per-drug CI are reported separately as a secondary breakdown (1.3/8-A7).

         Complexity: O(n log n) via a Fenwick tree over prediction ranks, validated
         against a brute-force O(n^2) reference on a 2,000-pair random subsample of
         every test fold; the assertion is written to runs/<run-id>/ci_validation.json
         (design 1.3 last paragraph + 9.6).
  * 1.4  Pearson r, Spearman rho (average ranks for ties)
  * 1.5  Kendall tau-b, r_m^2, and the Davis non-censored (y > 5) subset metrics (A6)

r_m^2 follows the algebraic form quoted in design.md 1.5:
    r_m2 = r2 * (1 - sqrt(|r2 - r0_2|)),  r0_2 = correlation without intercept,
i.e. the formulation used by the Davis/KIBA literature (Roy et al. / DeepDTA
`emetrics`), reproduced here so our r_m^2 column is comparable to published ones.

DISCLOSED DEPARTURE (audit m5): design 1.5 writes `sqrt(r2 - r0_2)` without the
absolute value. The `abs` is kept because it is what the DeepDTA/Roy reference
implementation does -- which is the whole point of the column, comparability to
published r_m^2 -- and because the argument is negative whenever a model's
through-origin fit beats its with-intercept fit, where the bare formula would return
NaN. The paper must carry this as a footnote; the quantity is otherwise identical.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "cell_keys",
    "mse_floor",
    "ci_ceiling",
    "reference_levels",
    "concordance_index",
    "concordance_index_bruteforce",
    "ci_components",
    "validate_ci_implementation",
    "rm2",
    "regression_metrics",
    "grouped_breakdown",
    "all_metrics",
]


# ================================= irreducible label-noise ceiling (design 2.5) ===
def cell_keys(drug_groups, target_groups) -> np.ndarray:
    """The cell of design 2.5: `(drug_group, target_group)`.

    Every setting in design 3 is a function of (canonical SMILES, sequence) only, so
    all pairs inside one cell have byte-identical inputs and every model is forced to
    emit one single prediction for them.
    """
    d = np.asarray(drug_groups).astype(str)
    t = np.asarray(target_groups).astype(str)
    return np.char.add(np.char.add(d, "\x1f"), t)


def mse_floor(y, cells, ref_means: dict | None = None) -> dict:
    """design 2.5.2, verbatim:

        y_bar_c      = mean{ y_p : p in S, cell(p) = c }
        MSE_floor(S) = (1/|S|) * sum_p ( y_p - y_bar_{cell(p)} )^2

    i.e. the within-cell label variance pooled over the evaluated set `S`. It is a
    LOWER BOUND on the MSE of any function of (SMILES, sequence) -- not a modelling
    assumption but a property of the released files.

    `ref_means` lets the cell means be taken from a wider set (the whole dataset)
    instead of from `S`. design 2.5.2 requires both numbers for the RANDOM split,
    where a cell can straddle the train/test boundary; their difference is the
    duplicate-input leakage term.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    cells = np.asarray(cells).ravel()
    if y.size == 0:
        return {"n": 0, "mse_floor": float("nan")}
    uniq, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    if ref_means is None:
        sums = np.bincount(inv, weights=y, minlength=uniq.size)
        means = sums / counts
        ybar = means[inv]
    else:
        ybar = np.array([ref_means.get(c, np.nan) for c in cells], dtype=np.float64)
        miss = ~np.isfinite(ybar)
        if miss.any():                      # unseen cell: fall back to its own value
            ybar[miss] = y[miss]
    resid = y - ybar
    multi = counts[inv] > 1
    return {
        "n": int(y.size),
        "n_cells": int(uniq.size),
        "n_cells_multi": int((counts > 1).sum()),
        "n_pairs_in_multi_cells": int(multi.sum()),
        "pct_pairs_in_multi_cells": round(100.0 * float(multi.mean()), 4),
        "mse_floor": float(np.mean(resid**2)),
        "mse_floor_multi_cells_only": (float(np.mean(resid[multi] ** 2))
                                       if multi.any() else 0.0),
        "means_from": "evaluated_set" if ref_means is None else "whole_dataset",
    }


def ci_ceiling(y, cells) -> dict:
    """design 2.5.2:

        CI_ceiling(S) = 1 - 0.5 * (# comparable pairs (i,j) with cell(i) = cell(j)) / Z

    Input-identical pairs must receive identical predictions, so each such
    comparable pair can contribute at most zeta(0) = 0.5.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    cells = np.asarray(cells).ravel()
    n = y.size
    if n < 2:
        return {"n": int(n), "ci_ceiling": float("nan")}
    total = n * (n - 1) // 2
    _, ycnt = np.unique(y, return_counts=True)
    tied_label = int(np.sum(ycnt * (ycnt - 1) // 2))
    Z = total - tied_label
    # comparable pairs that live inside one cell
    order = np.argsort(cells, kind="mergesort")
    c_sorted, y_sorted = cells[order], y[order]
    bounds = np.flatnonzero(c_sorted[1:] != c_sorted[:-1]) + 1
    within = 0
    for blk in np.split(np.arange(n), bounds):
        m = blk.size
        if m < 2:
            continue
        _, cnt = np.unique(y_sorted[blk], return_counts=True)
        within += m * (m - 1) // 2 - int(np.sum(cnt * (cnt - 1) // 2))
    return {
        "n": int(n),
        "Z": int(Z),
        "n_comparable_pairs_within_cells": int(within),
        "ci_ceiling": float(1.0 - 0.5 * within / Z) if Z else float("nan"),
    }


def reference_levels(y_eval, cells_eval, y_train=None) -> dict:
    """The two columns design 11.0 makes MANDATORY next to every MSE:

      * the constant predictor on the SAME evaluation set, and
      * the irreducible noise floor of that evaluation set.

    `y_train` gives the realistic constant predictor `mean(y_train)`; the
    best-possible constant (`mean(y_eval)`, i.e. Var(y_eval)) is reported too.
    """
    y_eval = np.asarray(y_eval, dtype=np.float64).ravel()
    out = {
        "n_eval": int(y_eval.size),
        "const_predictor_best_mse": float(np.var(y_eval)) if y_eval.size else float("nan"),
    }
    if y_train is not None and len(y_train):
        mu = float(np.mean(np.asarray(y_train, dtype=np.float64)))
        out["const_predictor_train_mean"] = mu
        out["const_predictor_mse"] = float(np.mean((y_eval - mu) ** 2))
    else:
        out["const_predictor_mse"] = out["const_predictor_best_mse"]
    out["noise_floor"] = mse_floor(y_eval, cells_eval)
    out["ci_ceiling"] = ci_ceiling(y_eval, cells_eval)
    return out


# --------------------------------------------------------------------- Fenwick tree
class _BIT:
    """Minimal Fenwick tree over 1..n for prefix counts."""

    __slots__ = ("n", "t")

    def __init__(self, n: int):
        self.n = n
        self.t = [0] * (n + 1)

    def add(self, i: int) -> None:
        t = self.t
        while i <= self.n:
            t[i] += 1
            i += i & (-i)

    def prefix(self, i: int) -> int:
        s = 0
        t = self.t
        while i > 0:
            s += t[i]
            i -= i & (-i)
        return s


# ------------------------------------------------------------------- CI components
def ci_components(y: np.ndarray, f: np.ndarray) -> dict:
    """Exact O(n log n) counts over the comparable pairs (y_i != y_j).

    Returns concordant / discordant / tied-prediction counts and Z, from which
    CI = (concordant + 0.5 * tied_pred) / Z.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    if y.shape != f.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs f {f.shape}")
    n = y.size
    if n < 2:
        return {"n": int(n), "Z": 0, "concordant": 0, "discordant": 0, "tied_pred": 0}

    # Rank predictions (1..m) so the BIT can count strictly-smaller / strictly-larger.
    f_uniq, f_rank = np.unique(f, return_inverse=True)
    f_rank = f_rank.astype(np.int64) + 1
    m = f_uniq.size

    # Process in blocks of equal y, ascending: when block b is processed, the tree holds
    # exactly the elements with strictly smaller y -- i.e. only comparable pairs count.
    order = np.argsort(y, kind="mergesort")
    y_s, r_s = y[order], f_rank[order]
    boundaries = np.flatnonzero(np.diff(y_s)) + 1
    blocks = np.split(np.arange(n), boundaries)

    bit = _BIT(m)
    inserted = 0
    conc = disc = tied = 0
    for blk in blocks:
        ranks = r_s[blk]
        for r in ranks:                      # y_current > y_inserted for all inserted
            lower = bit.prefix(int(r) - 1)   # f_inserted < f_current  -> concordant
            leq = bit.prefix(int(r))
            eq = leq - lower                 # f_inserted == f_current -> 0.5
            conc += lower
            tied += eq
            disc += inserted - leq
        for r in ranks:
            bit.add(int(r))
        inserted += len(ranks)

    Z = conc + disc + tied
    return {
        "n": int(n),
        "Z": int(Z),
        "concordant": int(conc),
        "discordant": int(disc),
        "tied_pred": int(tied),
        "n_pairs_total": int(n * (n - 1) // 2),
        "n_pairs_tied_label": int(n * (n - 1) // 2 - Z),
    }


def concordance_index(y: np.ndarray, f: np.ndarray) -> float:
    """The pinned CI (design 1.3). Returns nan when no comparable pair exists."""
    c = ci_components(y, f)
    if c["Z"] == 0:
        return float("nan")
    return float((c["concordant"] + 0.5 * c["tied_pred"]) / c["Z"])


def concordance_index_bruteforce(y: np.ndarray, f: np.ndarray) -> float:
    """O(n^2) reference implementation, written directly from the formula.

    Used only to validate `concordance_index` (design 1.3). Vectorised over the
    upper triangle; memory is O(n^2) so keep n <= a few thousand.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    dy = y[:, None] - y[None, :]
    df = f[:, None] - f[None, :]
    iu = np.triu_indices(y.size, k=1)
    dy, df = dy[iu], df[iu]
    comparable = dy != 0.0
    if not comparable.any():
        return float("nan")
    dy, df = dy[comparable], df[comparable]
    # Orient every comparable pair so that y_i > y_j, then apply zeta(f_i - f_j).
    df = np.where(dy > 0, df, -df)
    score = np.where(df > 0, 1.0, np.where(df == 0, 0.5, 0.0))
    return float(score.sum() / score.size)


def validate_ci_implementation(
    y: np.ndarray, f: np.ndarray, n_sub: int = 2000, seed: int = 4242, atol: float = 1e-12
) -> dict:
    """design 1.3 / 9.6: ci_validation.json for every run."""
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    n = y.size
    k = int(min(n_sub, n))
    idx = rng.choice(n, size=k, replace=False) if n > k else np.arange(n)
    fast = concordance_index(y[idx], f[idx])
    slow = concordance_index_bruteforce(y[idx], f[idx])
    both_nan = bool(np.isnan(fast) and np.isnan(slow))
    diff = float("nan") if both_nan else float(abs(fast - slow))
    ok = both_nan or diff <= atol
    out = {
        "subsample_size": k,
        "subsample_seed": seed,
        "ci_fast_onlogn": None if np.isnan(fast) else fast,
        "ci_bruteforce_on2": None if np.isnan(slow) else slow,
        "abs_difference": None if both_nan else diff,
        "tolerance": atol,
        "agree": bool(ok),
    }
    if not ok:
        raise AssertionError(f"CI implementations disagree: {out}")
    return out


# ------------------------------------------------------------------------- r_m^2
def rm2(y: np.ndarray, f: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    if y.size < 2 or np.allclose(f, f[0]) or np.allclose(y, y[0]):
        return {"rm2": float("nan"), "r2": float("nan"), "r0_2": float("nan"), "k": float("nan")}
    r = float(np.corrcoef(y, f)[0, 1])
    r2 = r * r
    denom = float(np.sum(f * f))
    k = float(np.sum(y * f) / denom) if denom > 0 else float("nan")
    # r0_2: squared correlation of the regression through the origin, y ~ k*f
    ss_res = float(np.sum((y - k * f) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r0_2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    val = r2 * (1.0 - np.sqrt(abs(r2 - r0_2)))
    return {"rm2": float(val), "r2": r2, "r0_2": r0_2, "k": k}


# ------------------------------------------------------------- the full metric set
def regression_metrics(y: np.ndarray, f: np.ndarray, with_ci_components: bool = True) -> dict:
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    n = y.size
    out: dict = {"n": int(n)}
    if n == 0:
        return out
    err = f - y
    out["mse"] = float(np.mean(err**2))
    out["rmse"] = float(np.sqrt(out["mse"]))
    out["mae"] = float(np.mean(np.abs(err)))
    out["y_mean"] = float(y.mean())
    out["pred_mean"] = float(f.mean())
    out["pred_std"] = float(f.std(ddof=0))

    const_pred = n < 2 or np.allclose(f, f[0]) or np.allclose(y, y[0])
    if const_pred:
        out["pearson"] = float("nan")
        out["pearson_p"] = float("nan")
        out["spearman"] = float("nan")
        out["spearman_p"] = float("nan")
        out["kendall_tau_b"] = float("nan")
        out["kendall_p"] = float("nan")
    else:
        pr = stats.pearsonr(y, f)
        sp = stats.spearmanr(y, f)           # average ranks for ties (design 1.4)
        kt = stats.kendalltau(y, f, variant="b", nan_policy="raise")
        out["pearson"] = float(pr[0])
        out["pearson_p"] = float(pr[1])
        out["spearman"] = float(sp[0])
        out["spearman_p"] = float(sp[1])
        out["kendall_tau_b"] = float(kt[0])
        out["kendall_p"] = float(kt[1])

    out.update({k: v for k, v in rm2(y, f).items()})
    comp = ci_components(y, f)
    out["ci"] = (
        float("nan") if comp["Z"] == 0
        else float((comp["concordant"] + 0.5 * comp["tied_pred"]) / comp["Z"])
    )
    if with_ci_components:
        out["ci_components"] = comp
    return out


def grouped_breakdown(
    y: np.ndarray, f: np.ndarray, groups: np.ndarray, min_n: int = 5
) -> dict:
    """Per-target / per-drug CI, Pearson, Spearman and MSE (design 1.3, 1.4, A7).

    Groups with fewer than `min_n` members or no comparable label pair are skipped
    for the ranking metrics; the counts of skipped groups are reported.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    groups = np.asarray(groups).ravel()
    uniq = np.unique(groups)
    per: dict[str, list] = {"ci": [], "pearson": [], "spearman": [], "mse": []}
    n_skipped = 0
    per_group = {}
    for g in uniq:
        m = groups == g
        if m.sum() < min_n:
            n_skipped += 1
            continue
        yg, fg = y[m], f[m]
        ci = concordance_index(yg, fg)
        pe = float("nan")
        sp = float("nan")
        if not (np.allclose(fg, fg[0]) or np.allclose(yg, yg[0])):
            pe = float(stats.pearsonr(yg, fg)[0])
            sp = float(stats.spearmanr(yg, fg)[0])
        mse = float(np.mean((fg - yg) ** 2))
        per_group[str(g)] = {"n": int(m.sum()), "ci": ci, "pearson": pe,
                             "spearman": sp, "mse": mse}
        per["ci"].append(ci)
        per["pearson"].append(pe)
        per["spearman"].append(sp)
        per["mse"].append(mse)

    def summ(vals):
        a = np.asarray(vals, dtype=np.float64)
        a = a[~np.isnan(a)]
        if a.size == 0:
            return {"n_groups": 0}
        return {
            "n_groups": int(a.size),
            "median": float(np.median(a)),
            "mean": float(a.mean()),
            "iqr_low": float(np.percentile(a, 25)),
            "iqr_high": float(np.percentile(a, 75)),
            "min": float(a.min()),
            "max": float(a.max()),
        }

    return {
        "n_groups_total": int(uniq.size),
        "n_groups_skipped_small": int(n_skipped),
        "min_n": int(min_n),
        "summary": {k: summ(v) for k, v in per.items()},
        "per_group": per_group,
    }


def all_metrics(
    y: np.ndarray,
    f: np.ndarray,
    drug_ids: np.ndarray | None = None,
    target_ids: np.ndarray | None = None,
    is_censored: np.ndarray | None = None,
    breakdowns: bool = True,
) -> dict:
    """Everything design.md section 1 asks for, in one dict (-> metrics.json)."""
    out = {"global": regression_metrics(y, f)}
    if is_censored is not None:
        is_censored = np.asarray(is_censored).ravel().astype(bool)
        if is_censored.any():
            m = ~is_censored
            # design 1.5 / A6: Davis metrics restricted to the non-censored (pKd > 5) mass
            out["noncensored"] = regression_metrics(np.asarray(y)[m], np.asarray(f)[m])
            out["censored_only"] = regression_metrics(
                np.asarray(y)[is_censored], np.asarray(f)[is_censored]
            )
    if breakdowns and target_ids is not None:
        out["per_target"] = grouped_breakdown(y, f, target_ids)
    if breakdowns and drug_ids is not None:
        out["per_drug"] = grouped_breakdown(y, f, drug_ids)
    return out
