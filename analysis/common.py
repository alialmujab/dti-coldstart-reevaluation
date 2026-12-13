"""Shared loading helpers for the post-hoc analysis (results-analyst).

NOT read by the runner. Lives in experiment/analysis/, imports experiment/src/stats.py
and never re-implements any statistic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(r"D:\ResearchSystem\projects\dti-deep-learning\experiment")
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
    """(dataset, regime, arm, setting) -> {'n_failed': k, 'n_present': n}."""
    out = {}
    for c in quarantined_cells():
        out[(c["dataset"], c["regime"], c["arm"], c["setting"])] = {
            "n_failed_folds": c["n_failed_folds"],
            "n_folds_present": c["n_folds_present"]}
    return out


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
