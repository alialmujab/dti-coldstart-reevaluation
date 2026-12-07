"""
calibrate_r6.py -- the R6 calibration replication (design.md 10, risk R6; hand-off 10).

Risk R6: "our re-implementations are simply weaker than the originals, making any
'collapse' claim unsafe". The pre-planned mitigation is to train M1 and M2 ONCE per
dataset on the DeepDTA release's OWN published fold files and print the result beside
the literature values of design 11.1 -- in the paper, not only the supplement.

What the published files contain (verified by data_prep.py, see
experiment/data/verification.json -> published_folds):
    folds/test_fold_setting1.txt   Davis 5,010 / KIBA 19,709 pair indices
    folds/train_fold_setting1.txt  5 training folds of equal size
    the indices are 0..n_obs-1 in the canonical DeepDTA pair order, which
    data_prep.py preserved as `pair_id`, and they cover every observed pair exactly once.

Protocol used here, stated explicitly because the release does not prescribe one:
    train = the union of published training folds 1-4
    val   = published training fold 5          (needed for early stopping; the
                                                original used a CV over these folds)
    test  = the published test fold
This is a deliberate, documented reading of "five of them for training and the
remaining one for testing": we spend one of the five training folds on model
selection rather than selecting on the test fold. The paper must say so.

Hyperparameters: the published centres (DeepDTA 32 filters / width 4; GraphDTA GIN
depth 5), NOT our tuned values -- this run is a calibration against the original
papers, not a tuned result. Pass --use-hpo to override.

CLI:
    python calibrate_r6.py --build-manifest      # write <ds>_published6.json once
    python calibrate_r6.py                       # build if needed, then run M1 + M2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import utils
from utils import CFG, repo_path, sha256_file, write_json

import data as datamod
import train as trainmod

SETTINGS = ["M1_deepdta", "M2_graphdta"]


def fold_files(dataset: str, datasets_root: Path) -> tuple[Path, Path]:
    d = datasets_root / dataset / "deepdta" / "folds"
    return d / "train_fold_setting1.txt", d / "test_fold_setting1.txt"


def build_manifest(dataset: str, datasets_root: Path, splits_dir: Path,
                   processed_dir: Path | None = None) -> Path:
    train_p, test_p = fold_files(dataset, datasets_root)
    for p in (train_p, test_p):
        if not p.is_file():
            raise FileNotFoundError(f"published fold file missing: {p}")
    train_folds = json.loads(train_p.read_text())
    test_idx = json.loads(test_p.read_text())
    bundle = datamod.load_bundle(dataset, processed_dir)

    all_idx = sorted([i for f in train_folds for i in f] + list(test_idx))
    if all_idx != list(range(bundle.n_pairs)):
        raise SystemExit(
            f"ABORT: published folds of {dataset} do not cover 0..{bundle.n_pairs - 1} "
            "exactly -- the processed pair order does not match the release "
            "(design 10/R2: a version mismatch invalidates comparability)."
        )
    train = np.sort(np.asarray([i for f in train_folds[:4] for i in f], dtype=np.int64))
    val = np.sort(np.asarray(train_folds[4], dtype=np.int64))
    test = np.sort(np.asarray(test_idx, dtype=np.int64))
    assert not (set(train) & set(val)) and not (set(train) & set(test)) \
        and not (set(val) & set(test))

    man = {
        "dataset": dataset,
        "regime": "published6",
        "k": 1,
        "unit": "pair (as published by the DeepDTA release)",
        "group_column": None,
        "n_pairs_total": bundle.n_pairs,
        "source_files": {
            str(train_p): sha256_file(train_p),
            str(test_p): sha256_file(test_p),
        },
        "protocol_note": "train = published training folds 1-4; val = training fold 5; "
                         "test = the published test fold (see calibrate_r6.py docstring)",
        "created": datetime.now().isoformat(timespec="seconds"),
        "code_commit": utils.git_commit(),
        "design_ref": "design.md 10 risk R6",
        "folds": [{
            "fold": 0,
            "train_pairs": train.tolist(),
            "val_pairs": val.tolist(),
            "test_pairs": test.tolist(),
            "n_pairs": {"train": int(train.size), "val": int(val.size),
                        "test": int(test.size)},
            "achieved_pair_pct": {
                "train": round(100.0 * train.size / bundle.n_pairs, 3),
                "val": round(100.0 * val.size / bundle.n_pairs, 3),
                "test": round(100.0 * test.size / bundle.n_pairs, 3),
            },
        }],
    }
    out = Path(splits_dir) / f"{dataset}_published6.json"
    write_json(out, man)
    # own checksum file: this manifest lives in data/splits_r6/, NOT in data/splits/,
    # so the curator's MANIFEST.sha256 remains the single authority for the main grid
    lines = [f"{sha256_file(p)}  {p.name}"
             for p in sorted(Path(splits_dir).glob("*.json"))]
    (Path(splits_dir) / "MANIFEST.sha256").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R6 calibration replication (design 10).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--datasets-root", type=Path,
                    default=Path(CFG["paths"]["datasets_root"]))
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--build-manifest", action="store_true",
                    help="only build the published6 manifests and exit")
    ap.add_argument("--use-hpo", action="store_true",
                    help="use the tuned params instead of the published centres")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)

    log = utils.get_logger("r6")
    splits_dir = Path(a.splits_dir or repo_path("splits_r6"))
    splits_dir.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        p = splits_dir / f"{ds}_published6.json"
        if not p.is_file():
            p = build_manifest(ds, a.datasets_root, splits_dir, a.processed_dir)
            log.info("built %s", p)
    if a.build_manifest:
        return 0

    hpo = None
    if a.use_hpo:
        sel = repo_path("results") / "hpo_selected.json"
        hpo = utils.read_json(sel) if sel.is_file() else None

    results = []
    for ds in a.datasets:
        for setting in a.settings:
            params = None
            if hpo:
                cell = f"{ds}_random_{setting}"
                params = hpo.get(cell, {}).get("best_params")
            res = trainmod.run_one(ds, "published6", 0, setting, params=params,
                                   quick=a.quick, allow_dirty=a.allow_dirty,
                                   run_root=a.run_root, splits_dir=splits_dir,
                                   processed_dir=a.processed_dir, tag="R6")
            g = res["metrics"]["test"]["global"]
            results.append({
                "dataset": ds, "setting": setting, "run_id": res["run_id"],
                "mse": g["mse"], "ci": g["ci"], "rm2": g["rm2"],
                "pearson": g["pearson"], "spearman": g["spearman"],
                "kendall_tau_b": g["kendall_tau_b"],
                "params": params or trainmod.default_params(setting),
            })
            log.info("R6 %s %s: MSE %.4f CI %.4f rm2 %.4f", ds, setting,
                     g["mse"], g["ci"], g["rm2"])

    out = repo_path("results") / "r6_calibration.json"
    write_json(out, {
        "design_ref": "design.md 10 risk R6 / 11.3 item 3",
        "comparison_note": "ONLY these figures are legitimately comparable to the "
                           "literature values tabulated in design.md 11.1, because "
                           "they use the publishers' own split files. Literature "
                           "values must be read from the original tables by "
                           "citation-verifier before they are printed beside these.",
        "runs": results,
    })
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
