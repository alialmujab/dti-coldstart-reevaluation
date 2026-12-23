"""Shared loading helpers for the post-hoc analysis (results-analyst).

NOT read by the runner. Lives in experiment/analysis/, imports experiment/src/stats.py
and never re-implements any statistic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Resolved from this file's own location (experiment/analysis/common.py -> experiment/),
# never from an absolute machine path: the repository is a submission item and is cloned.
EXP = Path(__file__).resolve().parents[1]
SRC = EXP / "src"
RESULTS = EXP / "results"
RUNS = EXP / "runs"
SPLITS = EXP / "data" / "splits"
OUT = RESULTS
FIGDIR = RESULTS / "figures"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np                      # noqa: E402
import polars as pl                     # noqa: E402
import stats as S                       # noqa: E402  (the design 7 implementation)

DATASETS = ("davis", "kiba")
REGIMES = ("random", "colddrug", "coldtarget")
TAU7 = list(S.TAU_SETTINGS)


def per_fold() -> pl.DataFrame:
    return pl.read_csv(RESULTS / "per_fold.csv")


def main_table() -> pl.DataFrame:
    return pl.read_csv(RESULTS / "main_table.csv")


def run_dirs(pf: pl.DataFrame, dataset: str, regime: str, setting: str,
             arm: str | None = None) -> list[Path]:
    """The per-fold run directories of one cell, ordered by fold.

    All folds are returned, including folds flagged as training failures: design 8.4.1
    G5 forbids filtering on an outcome-correlated criterion. A cell is either reported
    whole or not at all.
    """
    q = pf.filter((pl.col("dataset") == dataset) & (pl.col("regime") == regime)
                  & (pl.col("setting") == setting))
    q = q.filter(pl.col("arm").is_null() if arm is None else (pl.col("arm") == arm))
    q = q.sort("fold")
    out = []
    for rd in q["run_dir"].to_list():
        p = Path(rd)
        if not p.is_absolute():
            p = EXP / rd
        if not (p / "predictions.parquet").is_file():
            p = RUNS / Path(rd).name
        if not (p / "predictions.parquet").is_file():
            raise FileNotFoundError(f"{p}/predictions.parquet missing")
        out.append(p)
    if not out:
        raise KeyError(f"no runs for {dataset}/{regime}/{setting}/arm={arm}")
    return out


def quarantined_cells() -> list[dict]:
    ai = json.loads((RESULTS / "aggregate_integrity.json").read_text(encoding="utf-8"))
    return ai["quarantined_cells"]


def quarantine_index() -> dict:
    """(dataset, regime, arm, setting) -> flag census for every cell with k >= 1 folds
    flagged, including the cell's design 8.4.1 G5 `quarantine_status`.

    G5 is a THREE-way rule and this index covers the two non-clean branches:

      * `flagged_minority`     (1 <= k <= floor(n/2)) -- the cell IS published, as the
        **all-folds** mean +- SD with `n_folds_flagged`, the per-fold values and a
        footnote naming the flagged folds. It is not quarantined.
      * `quarantined_majority` (k > floor(n/2))       -- the cell publishes **no mean at
        all** and has no row in `main_table.csv`.

    Membership in this index therefore does NOT mean "not publishable" -- use
    `is_majority()` for that. The earlier analysis conflated the two because
    `aggregate.quarantine` deleted both kinds (audit 5 item C1).
    """
    out = {}
    for c in quarantined_cells():
        out[(c["dataset"], c["regime"], c["arm"], c["setting"])] = {
            "n_failed_folds": c["n_failed_folds"],
            "n_folds_present": c["n_folds_present"],
            "quarantine_status": c.get("quarantine_status"),
            "folds": c.get("folds"),
            "flagged_folds": flagged_folds(c)}
    return out


def flagged_folds(cell: dict) -> str:
    """The fold indices flagged in one cell, read from per_fold.csv (never guessed)."""
    pf = per_fold()
    q = pf.filter((pl.col("dataset") == cell["dataset"])
                  & (pl.col("regime") == cell["regime"])
                  & (pl.col("setting") == cell["setting"])
                  & (pl.col("arm").is_null() if cell["arm"] is None
                     else pl.col("arm") == cell["arm"])
                  & pl.col("training_failure")).sort("fold")
    return ",".join(str(f) for f in q["fold"].to_list())


def is_majority(qi: dict, dataset: str, regime: str, setting: str,
                arm=None) -> bool:
    """True iff the cell publishes NO mean at all under design 8.4.1 G5."""
    c = qi.get((dataset, regime, arm, setting))
    return bool(c) and c["quarantine_status"] == "quarantined_majority"


def is_minority(qi: dict, dataset: str, regime: str, setting: str,
                arm=None) -> bool:
    """True iff the cell is published as an all-folds mean with a flag count."""
    c = qi.get((dataset, regime, arm, setting))
    return bool(c) and c["quarantine_status"] == "flagged_minority"


def g5_footnote(qi: dict, dataset: str, regime: str, setting: str, arm=None) -> str:
    """The sentence design 8.4.1 G5 requires in the same place as the number."""
    c = qi.get((dataset, regime, arm, setting))
    if not c:
        return ""
    k, n = c["n_failed_folds"], c["n_folds_present"]
    if c["quarantine_status"] == "quarantined_majority":
        return (f"design 8.4.1 G5: {k} of {n} folds flagged "
                f"`does_not_beat_constant_predictor_on_val` (folds "
                f"{c['flagged_folds']}) -- a MAJORITY, so this cell publishes NO mean "
                "at all")
    return (f"{k} of {n} folds did not beat the training mean on validation (folds "
            f"{c['flagged_folds']}); design 8.4.1 G5 publishes the ALL-FOLDS mean with "
            f"n_folds_flagged = {k}, never a mean over the surviving folds")


def a5_manifest(dataset: str, control: str) -> dict:
    return json.loads((SPLITS / f"{dataset}_a5-{control}_k3.json").read_text(
        encoding="utf-8"))


def load_arm_on_E(run_dir: Path, eval_pairs: list[int]) -> pl.DataFrame:
    """One arm's test predictions restricted to E(k), sorted by pair_id."""
    df = S.load_predictions(run_dir, split="test")
    keep = set(int(x) for x in eval_pairs)
    df = df.filter(pl.col("pair_id").is_in(list(keep))).sort("pair_id")
    return df


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(f):
        return "n/a"
    return f"{f:.{nd}f}"
