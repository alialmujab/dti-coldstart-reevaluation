"""
stats.py -- the statistical inference of design.md section 7 and section 8.5.5.

This module is PURE RE-ANALYSIS: it reads the per-pair `predictions.parquet` files that
design 9.6 persists for exactly this purpose, and it never trains, never touches a GPU
and never needs a model. Nothing in here writes to `results/` on import; the caller
passes an explicit output path (`write_stats_csv`).

What is implemented, with the design clause each function serves:

  * design 7.1  grouped (cluster) bootstrap of the paired difference, 10,000 resamples,
                resampling unit = the regime's grouping unit (pairs / drugs / targets),
                BCa 95 % intervals and a bootstrap two-sided p-value.
                -> `cluster_bootstrap`, `paired_bootstrap`, `compare_from_runs`
  * design 7.2  SECONDARY fold-level paired tests: Wilcoxon signed-rank (with its
                n = 5 floor of p = 0.0625 attached to every result), Friedman +
                Nemenyi with a critical-difference diagram constant.
                -> `wilcoxon_fold_level`, `friedman_nemenyi`
  * design 7.3  the 36 pre-declared primary tests, Holm-Bonferroni WITHIN each cell
                plus a Benjamini-Hochberg view over all 36.
                -> `declared_family`, `holm_bonferroni`, `benjamini_hochberg`,
                   `apply_multiplicity`
  * design 7.4  effect sizes: Cliff's delta, Cohen's d, the retention ratio
                `R_CI = (CI - 0.5) / (CI_rand - 0.5)`, the absolute degradation and the
                control gap. -> `cliffs_delta`, `cohens_d`, `retention_r_ci`
  * design 7.5  RQ5 rank stability: Kendall tau-b between regimes over the settings'
                mean MSE, with a bootstrap CI and the pairwise reversal count.
                -> `rank_stability`, `rank_stability_bootstrap`
  * design 8.2.2 / 8.4.2 condition 3 / 8.5.5
                the grouped-bootstrap interval on `T_E`, `nu` and `delta`, and the
                MANDATORY GATE that decides whether `nu_share` may be reported at all.
                -> `a5_fold_inference`, `t_e_gate`
  * design 9.6  `results/stats.csv` with an explicit column contract.
                -> `STATS_COLUMNS`, `stats_row`, `write_stats_csv`

Three hard rules this module obeys, each of which has a unit test:

  1. **`y` stays float64 everywhere.** `assert_float64` refuses float32 input. On KIBA
     float32 merges distinct label values, which silently changes `Z` -- the denominator
     of the pinned CI (design 1.3) -- and therefore CI itself.
  2. **One CI definition only.** The pinned definition lives in `metrics.py` and is
     imported, never re-written. The bootstrap needs ~20,000 CI evaluations per
     comparison, which the O(n log n) pure-Python Fenwick implementation cannot deliver
     in reasonable time, so `_ci` evaluates the SAME quantity through the algebraic
     identity

         CI = (P + 0.5*T_f) / Z  =  0.5 * (1 + (P - Q) / Z)

     where `P - Q` is Kendall's concordant-minus-discordant count (SciPy's C
     implementation) and `Z = n(n-1)/2 - T_y`. `validate_ci_identity` asserts equality
     with `metrics.concordance_index` ON THE OBSERVED SAMPLE before any resampling, and
     the check is recorded in the output row. If it ever disagrees, the run aborts.
  3. **Wilcoxon is secondary and says so.** With 5 folds the two-sided exact minimum is
     p = 0.0625, so it can never reach 0.05 (design 4.3, 7.2). Every Wilcoxon result
     carries `is_primary = False`, `min_attainable_p` and a `floor_note`; no function
     here lets a Wilcoxon p drive a decision.

Honest limitations of the implementation, all surfaced in the output rows:

  * BCa acceleration is a jackknife over resampling units. For the random regime the
    unit is the PAIR, and a leave-one-pair-out jackknife over ~25,000 pooled pairs would
    cost 25,000 metric evaluations per comparison, so above `jackknife_max_units`
    (default 2,000) the units are partitioned into that many equal blocks and the
    jackknife is a block (delete-d) jackknife. The method actually used is reported in
    `ci_method` / `accel_method`; it is an approximation of `a`, not of the interval's
    percentile machinery.
  * The bootstrap p-value is the standard two-sided percentile p
    `2 * min( (1 + #{theta* <= 0}) / (B + 1), (1 + #{theta* >= 0}) / (B + 1) )`,
    clipped at 1. It is reported as `p_method = "bootstrap_two_sided_percentile"`.
  * design 7.3 declares "each model vs its matched single-view control" but does not
    pin WHICH control matches WHICH model, and names "C1" without choosing between
    `C1a_rf_ecfp` and `C1b_rf_ecfp_aac`. Both are therefore explicit arguments of
    `declared_family` with a documented default, and the resolved choice is written into
    the `notes` column of every row rather than hidden in code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats as sps

import metrics as M

try:                                    # utils imports config.yaml; keep stats.py
    from utils import CFG               # importable even if that ever fails
    _DEFAULT_RESAMPLES = int(CFG["evaluation"]["bootstrap_resamples"])
except Exception:                       # pragma: no cover - defensive only
    CFG = {}
    _DEFAULT_RESAMPLES = 10000

__all__ = [
    "RESAMPLE_UNIT_BY_REGIME", "unit_for_regime", "assert_float64",
    "load_predictions", "paired_predictions",
    "METRIC_FUNCS", "validate_ci_identity",
    "ClusterIndex", "BootstrapResult", "cluster_bootstrap", "paired_bootstrap",
    "compare_from_runs",
    "holm_bonferroni", "benjamini_hochberg", "declared_family", "apply_multiplicity",
    "wilcoxon_fold_level", "friedman_nemenyi", "nemenyi_critical_difference",
    "cliffs_delta", "cohens_d", "retention_r_ci", "absolute_degradation",
    "control_gap",
    "a5_fold_inference", "t_e_gate",
    "rank_stability", "rank_stability_bootstrap",
    "STATS_COLUMNS", "stats_row", "write_stats_csv", "stats_csv_contract",
]


# =============================================================================== units
# design 7.1 step 2: "Define the resampling unit = the regime's grouping unit: pairs for
# random, drugs for cold-drug, targets for cold-target." The A5 regimes inherit the unit
# of their parent cold regime (design 8.2.1 property 3).
RESAMPLE_UNIT_BY_REGIME = {
    "random": "pair",
    "colddrug": "drug",
    "coldtarget": "target",
    "a5-C1": "drug",
    "a5-C2": "target",
}


def unit_for_regime(regime: str) -> str:
    """design 7.1 step 2. Raises on an unknown regime rather than guessing a unit."""
    try:
        return RESAMPLE_UNIT_BY_REGIME[regime]
    except KeyError:
        raise ValueError(
            f"unknown regime {regime!r}: design 7.1 fixes the resampling unit per "
            f"regime and this module refuses to guess. Known: "
            f"{sorted(RESAMPLE_UNIT_BY_REGIME)}") from None


# ============================================================== float64 discipline
def assert_float64(a, name: str = "y") -> np.ndarray:
    """design 1.1/1.3: labels stay float64 on the whole inference path.

    float32 merges distinct KIBA label values; merged labels move pairs from
    "comparable" to "tied", which changes `Z` -- the denominator of the pinned CI --
    without any error being raised anywhere. So this is a hard failure, not a cast.
    """
    arr = np.asarray(a)
    if arr.dtype == np.float32:
        raise TypeError(
            f"{name} arrived as float32. design 1.3's Z counts pairs with DIFFERENT "
            "labels; float32 merges distinct KIBA values and silently changes Z (and "
            "therefore CI). Load the column as float64.")
    if arr.dtype != np.float64:
        arr = arr.astype(np.float64)
    return np.ascontiguousarray(arr.ravel())


# ================================================================== predictions I/O
def load_predictions(run_dir: Path | str, split: str = "test") -> "object":
    """Read one run's `predictions.parquet` (design 9.6) as a polars DataFrame.

    Columns: split, pair_id, drug_id, target_id, y, y_pred, is_censored.
    `y` must be stored as Float64; a Float32 column aborts (see `assert_float64`).
    """
    import polars as pl

    p = Path(run_dir) / "predictions.parquet"
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} does not exist. design 9.6 persists per-pair predictions precisely so "
            "that section 7's inference needs no retraining; without the file this "
            "comparison cannot be made.")
    df = pl.read_parquet(p)
    if df.schema.get("y") == pl.Float32:
        raise TypeError(f"{p}: column `y` is Float32 -- see assert_float64 "
                        "(design 1.3, Z depends on exact label equality)")
    if split is not None:
        df = df.filter(pl.col("split") == split)
    if df.height == 0:
        raise ValueError(f"{p} holds no rows with split == {split!r}")
    return df


def paired_predictions(run_dirs_a, run_dirs_b, unit: str, split: str = "test",
                       restrict_pair_ids=None) -> dict:
    """Pool folds and pair A against B pair-by-pair (design 7.1 step 1).

    The folds are identical across settings by construction (design 4.3), so pooling the
    per-pair predictions of the 5 folds and matching on `pair_id` is an exact pairing.
    A missing or extra `pair_id` is an error, not something to intersect away: it would
    mean the two settings were not evaluated on the same pairs.

    Returns `{y, f_a, f_b, pair_id, units, unit, n_pairs, n_units, run_dirs_a/b}`.
    """
    import polars as pl

    unit_col = {"pair": "pair_id", "drug": "drug_id", "target": "target_id"}[unit]

    def _pool(dirs):
        frames = [load_predictions(d, split) for d in dirs]
        out = pl.concat(frames, how="vertical_relaxed")
        if restrict_pair_ids is not None:
            keep = np.asarray(restrict_pair_ids, dtype=np.int64).tolist()
            out = out.filter(pl.col("pair_id").is_in(keep))
        if out["pair_id"].n_unique() != out.height:
            dupes = out.height - out["pair_id"].n_unique()
            raise ValueError(
                f"{dupes} duplicated pair_id(s) after pooling {len(dirs)} fold(s): the "
                "folds of one regime must partition the pairs (design 4.1). Pass one "
                "run directory per fold, from one regime only.")
        return out.sort("pair_id")

    A, B = _pool(run_dirs_a), _pool(run_dirs_b)
    if A.height != B.height or A["pair_id"].to_list() != B["pair_id"].to_list():
        raise ValueError(
            f"the two sides cover different pairs ({A.height} vs {B.height}): design 7.1 "
            "needs an exact pairing, so they must be the same folds of the same regime.")
    y_a = assert_float64(A["y"].to_numpy(), "y(A)")
    y_b = assert_float64(B["y"].to_numpy(), "y(B)")
    if not np.array_equal(y_a, y_b):
        raise ValueError("the two sides disagree on the labels of identical pair_ids -- "
                         "one of them was produced against a different processed data "
                         "version (audit MAJOR-9).")
    return {
        "y": y_a,
        "f_a": assert_float64(A["y_pred"].to_numpy(), "y_pred(A)"),
        "f_b": assert_float64(B["y_pred"].to_numpy(), "y_pred(B)"),
        "pair_id": A["pair_id"].to_numpy().astype(np.int64),
        "units": np.asarray(A[unit_col].to_list()).astype(str),
        "unit": unit,
        "n_pairs": int(A.height),
        "n_units": int(np.unique(np.asarray(A[unit_col].to_list()).astype(str)).size),
        "run_dirs_a": [str(Path(d).name) for d in run_dirs_a],
        "run_dirs_b": [str(Path(d).name) for d in run_dirs_b],
    }


# ======================================================================== metrics
def _mse(y: np.ndarray, f: np.ndarray) -> float:
    d = f - y
    return float(np.dot(d, d) / d.size)


def _ci(y: np.ndarray, f: np.ndarray) -> float:
    """The PINNED CI of design 1.3, evaluated through an algebraic identity.

    This is NOT a second definition. With `P` concordant, `Q` discordant and `T_f`
    tied-prediction counts over the comparable pairs (`y_i != y_j`),

        Z = P + Q + T_f = n(n-1)/2 - T_y
        CI = (P + 0.5*T_f) / Z = (0.5*Z + 0.5*(P - Q)) / Z = 0.5 * (1 + (P - Q) / Z)

    and `P - Q` is exactly Kendall's concordant-minus-discordant count, available from
    SciPy's C implementation of tau-b as `tau_b * sqrt((n0 - T_y) * (n0 - T_f))`.
    `validate_ci_identity` proves the equality against `metrics.concordance_index` on the
    observed sample before any bootstrap uses this function.

    Why it is needed: one comparison costs ~20,000 CI evaluations, and the pinned
    pure-Python Fenwick implementation in metrics.py is ~30 ms at n = 6,000.
    """
    n = y.size
    if n < 2:
        return float("nan")
    n0 = n * (n - 1) / 2.0
    _, cy = np.unique(y, return_counts=True)
    t_y = float(np.sum(cy * (cy - 1) / 2.0))
    Z = n0 - t_y
    if Z <= 0:
        return float("nan")                      # no comparable pair -> CI undefined
    _, cf = np.unique(f, return_counts=True)
    t_f = float(np.sum(cf * (cf - 1) / 2.0))
    if n0 - t_f <= 0:
        return 0.5                               # constant prediction: every pair ties
    tau_b = sps.kendalltau(y, f, variant="b")[0]
    if not np.isfinite(tau_b):
        return float("nan")
    d_pq = float(tau_b) * math.sqrt((n0 - t_y) * (n0 - t_f))
    return float(0.5 * (1.0 + d_pq / Z))


def _pearson(y: np.ndarray, f: np.ndarray) -> float:
    if y.size < 2 or np.ptp(y) == 0 or np.ptp(f) == 0:
        return float("nan")
    return float(np.corrcoef(y, f)[0, 1])


def _spearman(y: np.ndarray, f: np.ndarray) -> float:
    if y.size < 2 or np.ptp(y) == 0 or np.ptp(f) == 0:
        return float("nan")
    return float(sps.spearmanr(y, f).statistic)


# design 7.1 step 4: "for MSE, CI, Pearson, Spearman separately"
METRIC_FUNCS = {"mse": _mse, "ci": _ci, "pearson": _pearson, "spearman": _spearman}
# lower-is-better flag, used only for reporting the direction of a difference
METRIC_LOWER_IS_BETTER = {"mse": True, "ci": False, "pearson": False, "spearman": False}


def validate_ci_identity(y, f, atol: float = 1e-10) -> dict:
    """Assert `_ci` == `metrics.concordance_index` (design 1.3) on this exact sample.

    Called once per comparison before resampling; result recorded in the output row.
    Raises AssertionError on disagreement, in the spirit of `metrics.validate_ci_imple-
    mentation` (design 1.3 / 9.6).
    """
    y = assert_float64(y, "y")
    f = assert_float64(f, "y_pred")
    fast = _ci(y, f)
    pinned = M.concordance_index(y, f)
    both_nan = bool(np.isnan(fast) and np.isnan(pinned))
    diff = float("nan") if both_nan else abs(fast - pinned)
    ok = both_nan or diff <= atol
    out = {"ci_identity": "0.5*(1+(P-Q)/Z) vs metrics.concordance_index",
           "ci_fast": None if np.isnan(fast) else fast,
           "ci_pinned": None if np.isnan(pinned) else pinned,
           "abs_difference": None if both_nan else diff,
           "tolerance": atol, "agree": bool(ok), "n": int(y.size)}
    if not ok:
        raise AssertionError(
            "the bootstrap's CI shortcut disagrees with the pinned definition in "
            f"metrics.py: {out}. Inference aborted -- design 1.3 allows exactly one CI.")
    return out


# ============================================================== cluster resampling
class ClusterIndex:
    """Pair indices grouped by resampling unit (design 7.1 steps 2-3).

    `draw(rng)` resamples UNITS with replacement and returns the concatenated pair
    indices of the drawn units, keeping every pair of a drawn unit -- the dependence
    structure design 7.1 exists to respect ("test pairs share drugs and targets").
    """

    def __init__(self, units):
        u = np.asarray(units).astype(str).ravel()
        self.unit_names, inv = np.unique(u, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        self.flat = order.astype(np.int64)            # pair indices, grouped by unit
        counts = np.bincount(inv, minlength=self.unit_names.size).astype(np.int64)
        self.sizes = counts
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        self.n_units = int(self.unit_names.size)
        self.n_pairs = int(u.size)
        self.unit_of_pair = inv.astype(np.int64)

    # --- resample -----------------------------------------------------------------
    def draw(self, rng: np.random.Generator, n_draw: int | None = None) -> np.ndarray:
        k = self.n_units if n_draw is None else int(n_draw)
        if self.n_units == self.n_pairs and np.all(self.sizes == 1):
            # pair-level unit (random regime): the cluster bootstrap degenerates to the
            # ordinary iid pair bootstrap, and this fast path is exactly that.
            return rng.integers(0, self.n_pairs, size=k, dtype=np.int64)
        drawn = rng.integers(0, self.n_units, size=k, dtype=np.int64)
        sizes = self.sizes[drawn]
        total = int(sizes.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        pos = np.arange(total, dtype=np.int64) - np.repeat(offs, sizes)
        return self.flat[np.repeat(self.starts[drawn], sizes) + pos]

    # --- jackknife ----------------------------------------------------------------
    def blocks(self, max_blocks: int, seed: int) -> list[np.ndarray]:
        """Unit ids partitioned into <= `max_blocks` blocks, for the BCa acceleration.

        One block per unit when that is affordable (the textbook jackknife); otherwise a
        seeded random partition into `max_blocks` blocks (a delete-d jackknife). The
        choice is reported, never silently applied.
        """
        ids = np.arange(self.n_units, dtype=np.int64)
        if self.n_units <= max_blocks:
            return [np.array([i], dtype=np.int64) for i in ids]
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        return [b for b in np.array_split(ids, max_blocks) if b.size]

    def without(self, unit_ids: np.ndarray) -> np.ndarray:
        """All pair indices except those of `unit_ids` (leave-block-out jackknife)."""
        mask = np.ones(self.n_units, dtype=bool)
        mask[np.asarray(unit_ids, dtype=np.int64)] = False
        return np.flatnonzero(mask[self.unit_of_pair]).astype(np.int64)


# ===================================================================== BCa machinery
def _bca_levels(z0: float, accel: float, alpha: float) -> tuple[float, float]:
    """BCa percentile levels (Efron & Tibshirani): alpha1/alpha2 from z0 and a."""
    zl, zu = sps.norm.ppf(alpha / 2.0), sps.norm.ppf(1.0 - alpha / 2.0)

    def adj(z):
        denom = 1.0 - accel * (z0 + z)
        if denom == 0 or not np.isfinite(denom):
            return float("nan")
        return float(sps.norm.cdf(z0 + (z0 + z) / denom))

    return adj(zl), adj(zu)


@dataclass
class BootstrapResult:
    """One grouped-bootstrap inference (design 7.1)."""
    estimate: float
    ci_low: float
    ci_high: float
    ci_method: str
    alpha: float
    p_value: float
    p_method: str
    n_resamples: int
    n_valid_resamples: int
    unit: str
    n_units: int
    n_pairs: int
    seed: int
    z0: float = float("nan")
    accel: float = float("nan")
    accel_method: str = ""
    percentile_ci: tuple = (float("nan"), float("nan"))
    excludes_zero: bool = False
    replicates: np.ndarray | None = field(default=None, repr=False)
    notes: str = ""

    def as_dict(self, with_replicates: bool = False) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "replicates"}
        d["percentile_ci_low"], d["percentile_ci_high"] = self.percentile_ci
        d.pop("percentile_ci")
        if with_replicates and self.replicates is not None:
            d["replicates"] = self.replicates
        return d


def cluster_bootstrap(stat_fn, units, n_resamples: int | None = None, seed: int = 20261205,
                      alpha: float = 0.05, jackknife_max_units: int = 2000,
                      keep_replicates: bool = False,
                      bca: bool = True) -> BootstrapResult:
    """design 7.1: grouped (cluster) bootstrap of an arbitrary statistic, BCa 95 %.

    `stat_fn(pair_indices) -> float` is evaluated on the FULL sample once (the point
    estimate), on each of `n_resamples` unit-level resamples, and on the jackknife
    leave-block-out samples that give the acceleration `a`.

    The resampling unit is whatever `units` says; `unit_for_regime` maps the design's
    regimes onto it. `stat_fn` is normally a paired difference
    `metric(A) - metric(B)` evaluated on the SAME resample, which is what makes the
    comparison paired (design 7.1 step 1).
    """
    B = int(n_resamples if n_resamples is not None else _DEFAULT_RESAMPLES)
    ci = ClusterIndex(units)
    rng = np.random.default_rng(seed)
    theta_hat = float(stat_fn(np.arange(ci.n_pairs, dtype=np.int64)))

    reps = np.empty(B, dtype=np.float64)
    for b in range(B):
        reps[b] = stat_fn(ci.draw(rng))
    valid = reps[np.isfinite(reps)]
    n_valid = int(valid.size)
    if n_valid < 2:
        return BootstrapResult(
            estimate=theta_hat, ci_low=float("nan"), ci_high=float("nan"),
            ci_method="failed", alpha=alpha, p_value=float("nan"),
            p_method="bootstrap_two_sided_percentile", n_resamples=B,
            n_valid_resamples=n_valid, unit="",
            n_units=ci.n_units, n_pairs=ci.n_pairs, seed=seed,
            notes="fewer than 2 finite bootstrap replicates: the statistic is undefined "
                  "on almost every resample (e.g. no comparable label pair)")

    pct_low = float(np.quantile(valid, alpha / 2.0))
    pct_high = float(np.quantile(valid, 1.0 - alpha / 2.0))
    ci_method = "percentile"
    z0 = accel = float("nan")
    accel_method = "none"
    lo, hi = pct_low, pct_high
    note = ""

    if bca:
        prop_less = float(np.mean(valid < theta_hat))
        if 0.0 < prop_less < 1.0:
            z0 = float(sps.norm.ppf(prop_less))
            blocks = ci.blocks(jackknife_max_units, seed=seed + 1)
            accel_method = ("jackknife_units" if len(blocks) == ci.n_units
                            else f"jackknife_blocks(n={len(blocks)})")
            jk = np.array([stat_fn(ci.without(b)) for b in blocks], dtype=np.float64)
            jk = jk[np.isfinite(jk)]
            if jk.size >= 3:
                dev = jk.mean() - jk
                denom = 6.0 * (np.sum(dev ** 2) ** 1.5)
                accel = float(np.sum(dev ** 3) / denom) if denom > 0 else 0.0
            else:
                accel = 0.0
                accel_method += "+failed->a=0"
            a1, a2 = _bca_levels(z0, accel, alpha)
            if np.isfinite(a1) and np.isfinite(a2) and 0 < a1 < a2 < 1:
                lo = float(np.quantile(valid, a1))
                hi = float(np.quantile(valid, a2))
                ci_method = f"BCa({int((1 - alpha) * 100)}%)"
            else:
                note = ("BCa levels left (0,1) (z0=%.4f, a=%.4f); percentile interval "
                        "reported instead" % (z0, accel))
        else:
            note = ("the point estimate lies outside the replicate cloud "
                    f"(prop_less={prop_less}); z0 is infinite, percentile reported")

    # two-sided bootstrap p: how far the replicate cloud sits from 0
    le = float(np.sum(valid <= 0.0))
    ge = float(np.sum(valid >= 0.0))
    p = 2.0 * min((1.0 + le) / (n_valid + 1.0), (1.0 + ge) / (n_valid + 1.0))
    p = float(min(1.0, p))

    return BootstrapResult(
        estimate=theta_hat, ci_low=lo, ci_high=hi, ci_method=ci_method, alpha=alpha,
        p_value=p, p_method="bootstrap_two_sided_percentile", n_resamples=B,
        n_valid_resamples=n_valid, unit="", n_units=ci.n_units, n_pairs=ci.n_pairs,
        seed=seed, z0=z0, accel=accel, accel_method=accel_method,
        percentile_ci=(pct_low, pct_high),
        excludes_zero=bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0)),
        replicates=(valid if keep_replicates else None), notes=note)


def paired_bootstrap(y, f_a, f_b, units, metrics=("mse", "ci"),
                     n_resamples: int | None = None, seed: int = 20261205,
                     alpha: float = 0.05, unit_name: str = "",
                     jackknife_max_units: int = 2000,
                     keep_replicates: bool = False) -> dict:
    """design 7.1 in full, for one model pair (A, B) and a list of metrics.

    Returns `{metric: BootstrapResult}` where the statistic is
    `Delta = metric(A) - metric(B)` recomputed inside every resample, plus the key
    `"_ci_identity_check"` carrying the design 1.3 validation when CI was requested.

    Sign convention, fixed and documented: positive `Delta` means A scores HIGHER on the
    metric. For MSE (lower is better) a positive Delta therefore means A is WORSE.
    """
    y = assert_float64(y, "y")
    f_a = assert_float64(f_a, "y_pred(A)")
    f_b = assert_float64(f_b, "y_pred(B)")
    if not (y.size == f_a.size == f_b.size):
        raise ValueError(f"length mismatch: y {y.size}, A {f_a.size}, B {f_b.size}")
    out: dict = {}
    if "ci" in metrics:
        out["_ci_identity_check"] = {
            "A": validate_ci_identity(y, f_a), "B": validate_ci_identity(y, f_b)}
    for name in metrics:
        fn = METRIC_FUNCS[name]

        def stat(idx, fn=fn):
            yy = y[idx]
            return fn(yy, f_a[idx]) - fn(yy, f_b[idx])

        res = cluster_bootstrap(stat, units, n_resamples=n_resamples, seed=seed,
                                alpha=alpha, jackknife_max_units=jackknife_max_units,
                                keep_replicates=keep_replicates)
        res.unit = unit_name
        out[name] = res
    return out


def compare_from_runs(run_dirs_a, run_dirs_b, regime: str, metrics=("mse", "ci"),
                      n_resamples: int | None = None, seed: int = 20261205,
                      alpha: float = 0.05, split: str = "test",
                      restrict_pair_ids=None, keep_replicates: bool = False) -> dict:
    """The function `aggregate.py` calls: design 7.1 straight from two run directories.

    `run_dirs_a` / `run_dirs_b` are the per-fold run directories of settings A and B in
    ONE (dataset x regime) cell (design 7.1 step 1 pools the 5 folds). The resampling
    unit is derived from `regime` by `unit_for_regime`, so it cannot be set wrongly by
    hand.

    Returns `{"pairing": {...}, "results": {metric: BootstrapResult}}`.
    """
    unit = unit_for_regime(regime)
    pr = paired_predictions(run_dirs_a, run_dirs_b, unit, split=split,
                            restrict_pair_ids=restrict_pair_ids)
    res = paired_bootstrap(pr["y"], pr["f_a"], pr["f_b"], pr["units"], metrics=metrics,
                           n_resamples=n_resamples, seed=seed, alpha=alpha,
                           unit_name=unit, keep_replicates=keep_replicates)
    return {"pairing": {k: v for k, v in pr.items()
                        if k not in ("y", "f_a", "f_b", "pair_id", "units")},
            "results": res}


# ======================================================================= multiplicity
def holm_bonferroni(pvals, labels=None, alpha: float = 0.05) -> list[dict]:
    """design 7.3: Holm-Bonferroni step-down, the PRIMARY correction, within one cell.

    Adjusted p of the i-th smallest (1-based) is `max` over the prefix of
    `(m - i + 1) * p_i`, clipped at 1 (the monotone enforcement). Rejection is
    `p_adj <= alpha`, which is equivalent to the classic step-down stopping rule.
    """
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    if labels is None:
        labels = [f"t{i}" for i in range(m)]
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    adj_sorted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):          # rank = i-1
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj_sorted[rank] = min(1.0, running)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return [{"label": labels[i], "p_value": float(p[i]), "p_adj_holm": float(adj[i]),
             "reject_holm": bool(adj[i] <= alpha), "family_size": int(m),
             "alpha": float(alpha), "method": "holm-bonferroni"} for i in range(m)]


def benjamini_hochberg(pvals, labels=None, alpha: float = 0.05) -> list[dict]:
    """design 7.3: the BH-FDR view over all 36 tests, reported ALONGSIDE Holm.

    Adjusted p of the i-th smallest is the running minimum, from the largest downwards,
    of `m / i * p_i`, clipped at 1.
    """
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    if labels is None:
        labels = [f"t{i}" for i in range(m)]
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    adj_sorted = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m - 1, -1, -1):           # from the largest p downwards
        idx = order[rank]
        val = p[idx] * m / (rank + 1)
        running = min(running, val)
        adj_sorted[rank] = min(1.0, running)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return [{"label": labels[i], "p_value": float(p[i]), "p_adj_bh": float(adj[i]),
             "reject_bh": bool(adj[i] <= alpha), "family_size": int(m),
             "alpha": float(alpha), "method": "benjamini-hochberg"} for i in range(m)]


# design 7.3 declares the family BEFORE any run: per (dataset x regime) cell,
#   M1/M2/M3 each vs C1                        (3 tests)
# + each model vs its matched single-view control (3 tests)
# = 6 primary tests per cell, x 2 datasets x 3 regimes = 36.
#
# design 7.3 does NOT say which single-view control is "matched" to which model, nor
# whether "C1" is C1a (ECFP4 only, as the locked scope words it) or C1b (ECFP4 || AAC,
# the information-matched counterpart of M3 approved in section 13 item 4). Both are
# arguments here, with the defaults below, and the resolved mapping is written into the
# `notes` column of every row by `stats_row`.
PRIMARY_MODELS = ("M1_deepdta", "M2_graphdta", "M3_mlp")
RF_COMPARATOR_DEFAULT = "C1b_rf_ecfp_aac"
SINGLE_VIEW_DEFAULT = {"M1_deepdta": "C2_ligand_only",
                       "M2_graphdta": "C2_ligand_only",
                       "M3_mlp": "C2_ligand_only"}


def declared_family(models=PRIMARY_MODELS, rf: str = RF_COMPARATOR_DEFAULT,
                    single_view: dict | None = None) -> list[dict]:
    """The 6 pre-declared primary tests of one cell (design 7.3)."""
    sv = dict(SINGLE_VIEW_DEFAULT if single_view is None else single_view)
    fam = [{"setting_a": m, "setting_b": rf, "kind": "model_vs_rf"} for m in models]
    fam += [{"setting_a": m, "setting_b": sv[m], "kind": "model_vs_single_view"}
            for m in models]
    return fam


def apply_multiplicity(rows: list[dict], alpha: float = 0.05,
                       family_key: str = "family", p_key: str = "p_value",
                       primary_key: str = "is_primary") -> list[dict]:
    """design 7.3: Holm WITHIN each family, BH over ALL primary rows. Both, always.

    `rows` are stats rows (dicts). Rows whose `is_primary` is falsy are left untouched,
    so the secondary Wilcoxon / Friedman rows never consume alpha. Returns new dicts.
    """
    out = [dict(r) for r in rows]
    prim = [i for i, r in enumerate(out)
            if r.get(primary_key) and r.get(p_key) is not None
            and np.isfinite(float(r[p_key]))]
    families: dict[str, list[int]] = {}
    for i in prim:
        families.setdefault(str(out[i].get(family_key)), []).append(i)
    for fam, idxs in families.items():
        for rec in holm_bonferroni([out[i][p_key] for i in idxs], labels=idxs,
                                   alpha=alpha):
            i = rec["label"]
            out[i]["p_adj_holm"] = rec["p_adj_holm"]
            out[i]["reject_holm"] = rec["reject_holm"]
            out[i]["family_size"] = rec["family_size"]
    for rec in benjamini_hochberg([out[i][p_key] for i in prim], labels=prim,
                                  alpha=alpha):
        i = rec["label"]
        out[i]["p_adj_bh"] = rec["p_adj_bh"]
        out[i]["reject_bh"] = rec["reject_bh"]
        out[i]["bh_family_size"] = rec["family_size"]
    return out


# ============================================================ fold-level secondary
def wilcoxon_fold_level(a, b, alpha: float = 0.05) -> dict:
    """design 7.2: SECONDARY paired Wilcoxon signed-rank over the fold-level values.

    design 4.3 / 7.2: with n = 5 folds the exact two-sided minimum attainable p is
    2 / 2**5 = 0.0625, so this test CANNOT reach 0.05 and nothing may be concluded from
    its failure to do so. Every result therefore carries `is_primary = False`,
    `min_attainable_p` and `floor_note`; the primary inference is the grouped bootstrap.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"paired input required: {a.size} vs {b.size}")
    n = int(a.size)
    n_nonzero = int(np.count_nonzero(a - b))
    floor = 2.0 ** (1 - n_nonzero) if n_nonzero > 0 else float("nan")
    out = {"n_folds": n, "n_nonzero_differences": n_nonzero,
           "statistic": float("nan"), "p_value": float("nan"),
           "method": "wilcoxon_signed_rank_exact", "is_primary": False,
           "min_attainable_p": float(floor), "alpha": float(alpha),
           "median_difference": float(np.median(a - b)),
           "floor_note": (
               f"n = {n} folds ({n_nonzero} non-zero differences): the exact two-sided "
               f"minimum is p = {floor:.4f}. design 7.2 makes this test SECONDARY for "
               "exactly this reason; it corroborates the grouped bootstrap of design "
               "7.1 and never stands alone.")}
    if n_nonzero == 0:
        out["note"] = "all fold differences are exactly zero; no test performed"
        return out
    try:
        r = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided",
                         mode="exact" if n_nonzero <= 25 else "approx")
    except TypeError:                             # SciPy >= 1.9 renamed `mode`
        r = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided",
                         method="exact" if n_nonzero <= 25 else "approx")
    out["statistic"] = float(r.statistic)
    out["p_value"] = float(r.pvalue)
    return out


def nemenyi_critical_difference(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """design 7.2: the Nemenyi critical difference for a CD diagram.

        CD = q_alpha * sqrt( k(k+1) / (6N) ),  q_alpha = q_studentised_range(k, inf)/sqrt(2)

    `q_alpha` is computed from `scipy.stats.studentized_range`, not copied from a table;
    the unit test checks it against the published value q_0.05 = 2.850 for k = 6.
    """
    q = float(sps.studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0))
    return q * math.sqrt(k * (k + 1) / (6.0 * n_blocks))


def friedman_nemenyi(matrix, labels=None, alpha: float = 0.05,
                     lower_is_better: bool = True) -> dict:
    """design 7.2: Friedman over (folds x settings) + Nemenyi post-hoc, DESCRIPTIVE.

    `matrix[i, j]` is the metric of setting j on fold i (blocks = folds). Ranks are
    average ranks within each fold, rank 1 = best (smallest when `lower_is_better`).
    design 7.2: "Six settings and five blocks is low power; it is reported as a
    descriptive ranking aid, labelled as such" -- hence `is_primary = False`.
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f"need a (blocks x treatments) matrix, got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Friedman needs a complete block design: the matrix contains "
                         "non-finite values (a quarantined cell, design 8.4.1?). Drop "
                         "the setting or the fold explicitly rather than imputing.")
    N, k = X.shape
    signed = X if lower_is_better else -X
    ranks = np.apply_along_axis(sps.rankdata, 1, signed)      # average ranks for ties
    avg = ranks.mean(axis=0)
    fr = sps.friedmanchisquare(*[X[:, j] for j in range(k)])
    cd = nemenyi_critical_difference(k, N, alpha)
    se = math.sqrt(k * (k + 1) / (6.0 * N))
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = float(avg[i] - avg[j])
            q = abs(diff) / se
            p = float(1.0 - sps.studentized_range.cdf(q * math.sqrt(2.0), k, np.inf))
            pairs.append({"a": (labels[i] if labels else i),
                          "b": (labels[j] if labels else j),
                          "rank_difference": diff, "abs_rank_difference": abs(diff),
                          "p_nemenyi": p, "exceeds_cd": bool(abs(diff) > cd)})
    return {"n_blocks": int(N), "k": int(k), "labels": list(labels) if labels else None,
            "friedman_statistic": float(fr.statistic), "friedman_p": float(fr.pvalue),
            "df": int(k - 1), "average_ranks": avg.tolist(),
            "critical_difference": float(cd), "alpha": float(alpha),
            "pairwise": pairs, "is_primary": False,
            "note": ("design 7.2: Friedman + Nemenyi over %d blocks and %d settings is "
                     "low power and is reported as a DESCRIPTIVE ranking aid only."
                     % (N, k))}


# ======================================================================= effect sizes
def cliffs_delta(x, y) -> dict:
    """design 7.4: Cliff's delta, `(#(x>y) - #(x<y)) / (n_x * n_y)`.

    design 7.4 applies it "on the per-pair squared-error differences between two
    settings", i.e. `x = squared errors of A`, `y = squared errors of B`. Computed in
    O(n log n) by sorting `y` and counting with `searchsorted`, so it is usable on the
    full ~25,000-pair pooled test set.

    Note for interpretation: Cliff's delta is a DOMINANCE measure over two samples; it
    ignores the pairing, so it is reported next to -- never instead of -- the paired
    bootstrap of design 7.1.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        return {"delta": float("nan"), "n_x": int(x.size), "n_y": int(y.size)}
    ys = np.sort(y)
    less = np.searchsorted(ys, x, side="left")          # y < x  -> x greater
    leq = np.searchsorted(ys, x, side="right")          # y <= x
    n_greater = int(less.sum())
    n_less = int((y.size - leq).sum())                  # y > x  -> x less
    n_ties = int(x.size * y.size - n_greater - n_less)
    d = (n_greater - n_less) / float(x.size * y.size)
    mag = ("negligible" if abs(d) < 0.147 else "small" if abs(d) < 0.33
           else "medium" if abs(d) < 0.474 else "large")
    return {"delta": float(d), "n_x": int(x.size), "n_y": int(y.size),
            "n_x_greater": n_greater, "n_x_less": n_less, "n_ties": n_ties,
            "magnitude_romano": mag,
            "definition": "(#(x>y) - #(x<y)) / (n_x * n_y)"}


def cohens_d(a, b, paired: bool = False) -> dict:
    """design 7.4: Cohen's d on the fold-level means, "for comparability with #39".

    Both forms are returned, because they are not the same number and #39's `d = 1.31`
    convention is not stated: `d` with the pooled SD (the classic Cohen's d) and `d_z`
    on the paired differences. `paired=True` only switches which one the `d` key holds;
    both are always present.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return {"d": float("nan"), "n_a": int(na), "n_b": int(nb)}
    va, vb = a.var(ddof=1), b.var(ddof=1)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d_pooled = float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")
    d_z = float("nan")
    if na == nb:
        diff = a - b
        sd = diff.std(ddof=1)
        d_z = float(diff.mean() / sd) if sd > 0 else float("nan")
    return {"d": d_z if paired else d_pooled, "d_pooled": d_pooled, "d_z_paired": d_z,
            "pooled_sd": float(sp), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "n_a": int(na), "n_b": int(nb),
            "definition": "d_pooled = (mean_a - mean_b)/s_pooled ; d_z = mean(a-b)/sd(a-b)"}


def retention_r_ci(ci_regime: float, ci_random: float, eps: float = 1e-9) -> dict:
    """design 7.4: `R_CI = (CI_regime - 0.5) / (CI_random - 0.5)` -- the headline number.

    "what fraction of the achieved ranking skill above chance survives". Undefined (and
    returned as nan with a reason) when the random-split CI is at or below chance, since
    the denominator then carries no skill to retain.
    """
    out = {"r_ci": float("nan"), "ci_regime": float(ci_regime),
           "ci_random": float(ci_random),
           "definition": "(CI_regime - 0.5) / (CI_random - 0.5)", "reason": ""}
    den = float(ci_random) - 0.5
    if not np.isfinite(ci_regime) or not np.isfinite(ci_random):
        out["reason"] = "CI is not finite (no comparable label pair?)"
        return out
    if den <= eps:
        out["reason"] = (f"CI_random = {ci_random:.6f} is at or below the chance level "
                         "0.5: there is no skill above chance to retain, so R_CI is "
                         "undefined and must not be printed")
        return out
    out["r_ci"] = (float(ci_regime) - 0.5) / den
    return out


def absolute_degradation(mse_regime: float, mse_random: float) -> float:
    """design 7.4: `Delta_MSE = MSE(regime) - MSE(random)`, same setting, same dataset."""
    return float(mse_regime) - float(mse_random)


def control_gap(mse_model: float, mse_controls) -> dict:
    """design 7.4: `G = MSE(model) - MSE(best single-view control)`; `G >= 0` means the
    model is not beating a shortcut."""
    c = np.asarray(list(mse_controls), dtype=np.float64)
    best = float(np.nanmin(c)) if c.size else float("nan")
    g = float(mse_model) - best
    return {"control_gap": g, "best_control_mse": best,
            "model_beats_all_controls": bool(g < 0),
            "definition": "G = MSE(model) - min MSE(single-view controls)"}


# ================================================= A5 decomposition and the T_E gate
def a5_fold_inference(y, f_cold, f_warm, f_full, units, n_resamples: int | None = None,
                      seed: int = 20261205, alpha: float = 0.05,
                      keep_replicates: bool = False) -> dict:
    """design 8.2.2 + 8.5.5: grouped-bootstrap intervals on `T_E`, `nu` and `delta`.

    All three arms are scored on the SAME evaluation pairs `E(k)` (design 8.2.1), so

        T_E = MSE_cold - MSE_full,  nu = MSE_cold - MSE_warm,  delta = MSE_warm - MSE_full

    and `nu + delta = T_E` exactly, replicate by replicate, because every resample draws
    ONE set of units and scores all three arms on it. `units` is the grouping entity of
    the control (drug_group for C1, target_group for C2; design 7.1 step 2).

    Returns the three `BootstrapResult`s, the identity residuals, and the `T_E` gate of
    design 8.4.2 condition 3.
    """
    y = assert_float64(y, "y")
    fc = assert_float64(f_cold, "y_pred(cold)")
    fw = assert_float64(f_warm, "y_pred(warm)")
    ff = assert_float64(f_full, "y_pred(full)")
    if not (y.size == fc.size == fw.size == ff.size):
        raise ValueError("the three arms must be scored on identical pairs "
                         f"(design 8.2.1): {y.size}/{fc.size}/{fw.size}/{ff.size}")

    def mk(which):
        def stat(idx):
            yy = y[idx]
            mc, mw, mf = _mse(yy, fc[idx]), _mse(yy, fw[idx]), _mse(yy, ff[idx])
            return {"T_E": mc - mf, "nu": mc - mw, "delta": mw - mf}[which]
        return stat

    res = {}
    for which in ("T_E", "nu", "delta"):
        # the SAME seed for the three statistics => the same unit resamples => the
        # identity holds replicate by replicate, which the unit test checks
        r = cluster_bootstrap(mk(which), units, n_resamples=n_resamples, seed=seed,
                              alpha=alpha, keep_replicates=True)
        res[which] = r
    resid_point = abs(res["nu"].estimate + res["delta"].estimate - res["T_E"].estimate)
    rp = [r.replicates for r in res.values()]
    resid_repl = float(np.max(np.abs(rp[1] + rp[2] - rp[0]))) if all(
        x is not None and x.size == rp[0].size for x in rp) else float("nan")
    if not keep_replicates:
        for r in res.values():
            r.replicates = None
    gate = t_e_gate(res["T_E"])
    return {"T_E": res["T_E"], "nu": res["nu"], "delta": res["delta"],
            "identity_residual_point": float(resid_point),
            "identity_residual_max_replicate": resid_repl,
            "t_e_gate": gate,
            "n_pairs": int(y.size), "n_units": int(np.unique(np.asarray(units)).size)}


def t_e_gate(t_e_result: BootstrapResult, alpha: float = 0.05) -> dict:
    """design 8.4.2 condition 3 (and design 8.2.2): the MANDATORY `nu_share` gate.

    `nu_share = nu / T_E` may be computed and reported ONLY if `T_E` is bounded away
    from zero by its grouped-bootstrap BCa interval. This function is the one that
    decides, and it returns an explicit boolean plus the reason, so the caller never has
    to re-derive the rule:

        passes = True   <=>  the BCa interval of T_E lies strictly on one side of 0

    When it returns `passes = False`, design 8.2.2 and 8.4 require `nu` and `delta` to
    be reported in ABSOLUTE units with no ratio, and the fourth row of design 8.4 ("no
    decomposition claim at all") applies.
    """
    r = t_e_result
    lo, hi = float(r.ci_low), float(r.ci_high)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return {"passes": False, "condition": "design 8.4.2 condition 3",
                "reason": (f"the bootstrap interval on T_E is not finite "
                           f"(ci_method={r.ci_method}, {r.notes or 'no note'}): T_E "
                           "cannot be shown to be bounded away from 0, so nu_share is "
                           "suppressed"),
                "T_E": float(r.estimate), "ci_low": lo, "ci_high": hi,
                "ci_method": r.ci_method, "alpha": float(r.alpha)}
    excludes = (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)
    if excludes:
        reason = (f"T_E = {r.estimate:.6f} with {r.ci_method} interval "
                  f"[{lo:.6f}, {hi:.6f}], which excludes 0: T_E is bounded away from "
                  "zero, so nu_share may be reported if design 8.4.2 conditions 1, 2 "
                  "and 4 also hold (this function decides condition 3 only)")
    else:
        reason = (f"T_E = {r.estimate:.6f} with {r.ci_method} interval "
                  f"[{lo:.6f}, {hi:.6f}], which CONTAINS 0: design 8.4.2 condition 3 "
                  "fails, nu_share is suppressed, and design 8.4 row 4 applies -- "
                  "report nu and delta in absolute units and make no decomposition "
                  "claim")
    return {"passes": bool(excludes), "condition": "design 8.4.2 condition 3",
            "reason": reason, "T_E": float(r.estimate), "ci_low": lo, "ci_high": hi,
            "ci_method": r.ci_method, "alpha": float(r.alpha),
            "p_value": float(r.p_value), "unit": r.unit, "n_units": int(r.n_units)}


def nu_share_interval(y, f_cold, f_warm, f_full, units, n_resamples: int | None = None,
                      seed: int = 20261205, alpha: float = 0.05) -> dict:
    """design 8.5.5: a bootstrap interval on `nu_share = nu / T_E`, computed ONLY after
    `t_e_gate` passes. Returns `{"available": False, "reason": ...}` otherwise, so a
    suppressed share can never acquire an interval by accident."""
    base = a5_fold_inference(y, f_cold, f_warm, f_full, units,
                             n_resamples=n_resamples, seed=seed, alpha=alpha)
    if not base["t_e_gate"]["passes"]:
        return {"available": False, "reason": base["t_e_gate"]["reason"],
                "t_e_gate": base["t_e_gate"]}
    y = assert_float64(y, "y")
    fc, fw, ff = (assert_float64(f_cold), assert_float64(f_warm),
                  assert_float64(f_full))

    def stat(idx):
        yy = y[idx]
        mc, mw, mf = _mse(yy, fc[idx]), _mse(yy, fw[idx]), _mse(yy, ff[idx])
        t = mc - mf
        return float("nan") if t == 0.0 else (mc - mw) / t

    r = cluster_bootstrap(stat, units, n_resamples=n_resamples, seed=seed, alpha=alpha)
    return {"available": True, "result": r, "t_e_gate": base["t_e_gate"],
            "note": ("the ratio's bootstrap distribution is heavy-tailed whenever a "
                     "replicate's T_E approaches 0; the interval is reported with its "
                     "n_valid_resamples so that instability is visible")}


# ===================================================================== RQ5 stability
def rank_stability(mse_by_regime: dict, lower_is_better: bool = True) -> dict:
    """design 7.5: Kendall tau-b between regimes over the settings' mean metric.

    `mse_by_regime = {regime: {setting: value}}`. Settings present in every regime are
    used (the intersection), ranked within each regime, and tau-b plus the pairwise
    reversal count are reported for every regime pair -- "the reversal count is reported
    alongside, as #57 does".
    """
    regimes = list(mse_by_regime)
    common = set.intersection(*[set(mse_by_regime[r]) for r in regimes]) if regimes \
        else set()
    settings = sorted(common)
    if len(settings) < 3:
        raise ValueError(f"only {len(settings)} setting(s) shared by all regimes "
                         f"({regimes}); tau over fewer than 3 items is meaningless")
    vals = {r: np.array([float(mse_by_regime[r][s]) for s in settings]) for r in regimes}
    sign = 1.0 if lower_is_better else -1.0
    ranks = {r: sps.rankdata(sign * vals[r]) for r in regimes}
    rows = []
    for i in range(len(regimes)):
        for j in range(i + 1, len(regimes)):
            ra, rb = regimes[i], regimes[j]
            kt = sps.kendalltau(ranks[ra], ranks[rb], variant="b")
            rev = int(sum(1 for a in range(len(settings))
                          for b in range(a + 1, len(settings))
                          if (ranks[ra][a] - ranks[ra][b]) *
                             (ranks[rb][a] - ranks[rb][b]) < 0))
            rows.append({"regime_a": ra, "regime_b": rb,
                         "kendall_tau_b": float(kt.statistic),
                         "p_value": float(kt.pvalue),
                         "n_settings": len(settings), "n_reversals": rev,
                         "n_comparable_setting_pairs":
                             len(settings) * (len(settings) - 1) // 2,
                         "is_primary": False,
                         "note": ("design 7.5: tau over %d items is coarse; the "
                                  "reversal count is reported alongside."
                                  % len(settings))})
    return {"settings": settings, "ranks": {r: ranks[r].tolist() for r in regimes},
            "pairs": rows}


def rank_stability_bootstrap(preds_by_regime: dict, units_by_regime: dict,
                             metric: str = "mse", n_resamples: int | None = None,
                             seed: int = 20261205, alpha: float = 0.05) -> dict:
    """design 7.5: bootstrap CIs on tau, "obtained from section 7.1's resamples".

    `preds_by_regime = {regime: {setting: (y, f)}}` -- the pooled per-pair labels and
    predictions of that regime (arrays of equal length within a regime);
    `units_by_regime = {regime: units}` the matching resampling units.

    Each replicate draws one unit resample PER REGIME (the regimes have different test
    pairs and different units, so they cannot share a resample), recomputes every
    setting's metric, re-ranks, and recomputes tau. The interval is a PERCENTILE
    interval: BCa is not available here, because the statistic is a function of several
    independent resampling designs at once and no single jackknife defines its
    acceleration. That is stated in `ci_method` rather than hidden.
    """
    B = int(n_resamples if n_resamples is not None else _DEFAULT_RESAMPLES)
    fn = METRIC_FUNCS[metric]
    lower = METRIC_LOWER_IS_BETTER[metric]
    regimes = list(preds_by_regime)
    idxs = {r: ClusterIndex(units_by_regime[r]) for r in regimes}
    observed = rank_stability(
        {r: {s: fn(assert_float64(v[0]), assert_float64(v[1]))
             for s, v in preds_by_regime[r].items()} for r in regimes},
        lower_is_better=lower)
    keys = [(p["regime_a"], p["regime_b"]) for p in observed["pairs"]]
    acc: dict = {k: [] for k in keys}
    rng = np.random.default_rng(seed)
    for _ in range(B):
        per = {}
        for r in regimes:
            idx = idxs[r].draw(rng)
            per[r] = {s: fn(assert_float64(v[0])[idx], assert_float64(v[1])[idx])
                      for s, v in preds_by_regime[r].items()}
        try:
            rep = rank_stability(per, lower_is_better=lower)
        except Exception:
            continue
        for p in rep["pairs"]:
            acc[(p["regime_a"], p["regime_b"])].append(p["kendall_tau_b"])
    out = []
    for p in observed["pairs"]:
        v = np.asarray(acc[(p["regime_a"], p["regime_b"])], dtype=np.float64)
        v = v[np.isfinite(v)]
        row = dict(p)
        row.update({
            "ci_low": float(np.quantile(v, alpha / 2)) if v.size > 1 else float("nan"),
            "ci_high": float(np.quantile(v, 1 - alpha / 2)) if v.size > 1 else float("nan"),
            "ci_method": "percentile (BCa not applicable: several resampling designs)",
            "n_resamples": B, "n_valid_resamples": int(v.size), "seed": seed,
            "metric": metric})
        out.append(row)
    return {"settings": observed["settings"], "pairs": out}


# ===================================================================== results/stats.csv
# design 9.6: "one script globs runs/*/metrics.json -> ... results/stats.csv". This is
# the column contract of that file. One row per inference result, long format, so that
# bootstrap rows, Wilcoxon rows, Friedman rows, effect sizes and the A5 decomposition
# all live in one table and every one of them carries its run-ids.
STATS_COLUMNS = [
    "analysis",            # grouped_bootstrap | wilcoxon | friedman | nemenyi |
                           # effect_size | a5_decomposition | rank_stability
    "design_ref",          # the clause of design.md the row implements
    "dataset", "regime", "control", "fold",
    "setting_a", "setting_b", "arm_a", "arm_b",
    "metric", "estimate", "ci_low", "ci_high", "ci_method", "alpha",
    "p_value", "p_method", "is_primary",
    "family", "family_size", "p_adj_holm", "reject_holm",
    "bh_family_size", "p_adj_bh", "reject_bh",
    "effect_size_name", "effect_size",
    "unit", "n_units", "n_pairs", "n_resamples", "n_valid_resamples", "seed",
    "z0", "accel", "accel_method",
    "percentile_ci_low", "percentile_ci_high", "excludes_zero",
    "gate_passes", "gate_reason",
    "run_ids_a", "run_ids_b", "notes",
]


def stats_csv_contract() -> dict:
    """Machine-readable description of `results/stats.csv` for the writing stage."""
    return {
        "path": "results/stats.csv",
        "design_ref": "design.md 9.6 (single aggregation point), 7.1-7.5, 8.5.5",
        "format": "long: one row per inference result",
        "columns": STATS_COLUMNS,
        "conventions": {
            "estimate": "for grouped_bootstrap rows: Delta = metric(A) - metric(B); "
                        "positive means A scores HIGHER, which for MSE means A is WORSE",
            "is_primary": "True only for the 36 pre-declared tests of design 7.3; "
                          "Wilcoxon / Friedman / Nemenyi rows are False by design 7.2",
            "p_adj_holm": "Holm-Bonferroni WITHIN the `family` (one (dataset x regime) "
                          "cell, 6 tests); primary correction",
            "p_adj_bh": "Benjamini-Hochberg over all primary rows (36); reported "
                        "alongside, never instead",
            "gate_passes": "design 8.4.2 condition 3 for a5_decomposition rows: "
                           "whether T_E's interval excludes 0 and nu_share may exist",
            "unit": "the design 7.1 resampling unit: pair | drug | target",
        },
    }


def stats_row(**kw) -> dict:
    """A `results/stats.csv` row with every contract column present (None if unset)."""
    unknown = set(kw) - set(STATS_COLUMNS)
    if unknown:
        raise KeyError(f"not in the stats.csv contract: {sorted(unknown)}. Add the "
                       "column to STATS_COLUMNS deliberately, or put it in `notes`.")
    row = {c: None for c in STATS_COLUMNS}
    row.update(kw)
    return row


def bootstrap_rows(results: dict, *, analysis: str = "grouped_bootstrap",
                   design_ref: str = "design.md 7.1", is_primary: bool = True,
                   **ident) -> list[dict]:
    """Turn `{metric: BootstrapResult}` (from `paired_bootstrap`) into stats.csv rows."""
    rows = []
    for metric, r in results.items():
        if metric.startswith("_") or not isinstance(r, BootstrapResult):
            continue
        d = r.as_dict()
        rows.append(stats_row(
            analysis=analysis, design_ref=design_ref, metric=metric,
            estimate=d["estimate"], ci_low=d["ci_low"], ci_high=d["ci_high"],
            ci_method=d["ci_method"], alpha=d["alpha"], p_value=d["p_value"],
            p_method=d["p_method"], is_primary=is_primary, unit=d["unit"],
            n_units=d["n_units"], n_pairs=d["n_pairs"], n_resamples=d["n_resamples"],
            n_valid_resamples=d["n_valid_resamples"], seed=d["seed"], z0=d["z0"],
            accel=d["accel"], accel_method=d["accel_method"],
            percentile_ci_low=d["percentile_ci_low"],
            percentile_ci_high=d["percentile_ci_high"],
            excludes_zero=d["excludes_zero"], notes=d["notes"], **ident))
    return rows


def write_stats_csv(rows: list[dict], path: Path | str):
    """Write `results/stats.csv` (design 9.6). The path is always explicit.

    Rows are normalised to the contract, so a missing key becomes null rather than a
    shifted column. Returns the polars DataFrame that was written.
    """
    import polars as pl

    norm = []
    for r in rows:
        base = {c: None for c in STATS_COLUMNS}
        for k, v in r.items():
            if k not in base:
                raise KeyError(f"{k!r} is not in the stats.csv contract "
                               f"(STATS_COLUMNS); use `notes` or extend the contract")
            base[k] = v
        norm.append(base)
    if norm:
        df = pl.DataFrame(norm, infer_schema_length=None).select(STATS_COLUMNS)
    else:
        df = pl.DataFrame({c: [] for c in STATS_COLUMNS})
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(p)
    return df


def write_stats_json(obj, path: Path | str) -> Path:
    """Companion dump for the structures that do not fit a flat row (Nemenyi pairwise
    matrices, gate reasons, the CI identity checks)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p


if __name__ == "__main__":                                  # pragma: no cover
    print(json.dumps(stats_csv_contract(), indent=2))
