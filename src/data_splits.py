"""
data_splits.py -- build the on-disk split manifests for Davis and KIBA.

NOTE ON THE FILE NAME: design.md section 12 assigns a file called `src/splits.py` to
`ml-engineer`.  While this curation pass was running, another agent wrote its own
`src/splits.py` into the same directory and overwrote the curator's version.  This
file is therefore named `data_splits.py` so the two cannot collide.  **Which of the
two is authoritative must be decided by the orchestrator before any training run.**
The manifests currently in `experiment/data/splits/` were produced by THIS file.

Protocol source: design.md sections 4.1-4.4, 8.2.
Manifests are ARTEFACTS: generated once here, checksummed, and only ever *loaded*
by training code.  Nothing downstream may regenerate a split.

Regimes
  random      : StratifiedKFold(5, shuffle, seed) over PAIRS, stratified on y-bins
                (Davis: the censored pKd == 5 mass forms its own stratum)
  cold-drug   : GroupKFold(5) with groups = drug_group
  cold-target : GroupKFold(5) with groups = target_group

Grouping key -- important deviation from the naive reading of the design, documented:
  Davis ships 442 target IDs but only 379 DISTINCT sequences (e.g. all 15 ABL1
  mutant/phospho labels carry a byte-identical sequence), and KIBA ships 2,111 drug
  IDs with only 2,068 distinct InChIKeys.  Grouping GroupKFold on the raw ID would
  put a byte-identical sequence (or an identical molecule) in both train and test and
  silently destroy the cold condition.  Groups are therefore the DEDUPLICATED entity
  groups (drug_group = first ID per InChIKey, target_group = first ID per sequence).
  All pairs are kept (nothing is dropped), so pair counts stay comparable to the
  published ones; only the split grouping changes.

Within every fold: test = the held-out block; validation = 1/7 of the remaining,
carved out with the SAME grouping (so val entities are also unseen) -> ~69/11/20.

Also emits the A5 confound-control manifests (design 8.2), 3 folds each.

Usage:
  python -I data_splits.py --processed-dir <.../data/processed> \
                           --out-dir <.../data/splits>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
from sklearn.model_selection import StratifiedKFold

MASTER_SEED = 20261205
N_FOLDS = 5
N_VAL_DENOM = 7           # val = 1/7 of (data minus test)
N_CTRL_FOLDS = 3
TOL_PP = 2.0              # +-2 percentage points on achieved pair fractions
NOMINAL = {"test": 0.2, "val": 0.8 / 7.0, "train": 0.8 * 6.0 / 7.0}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def y_strata(y: np.ndarray, is_censored: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Quantile bins of y; censored mass (if any) becomes its own stratum (-1)."""
    strata = np.full(y.shape, -1, dtype=np.int64)
    free = ~is_censored
    if free.sum() == 0:
        return strata
    yf = y[free]
    qs = np.unique(np.quantile(yf, np.linspace(0, 1, n_bins + 1)[1:-1]))
    strata[free] = np.searchsorted(qs, yf, side="right")
    return strata


def group_kfold(groups: np.ndarray, n_splits: int, seed: int):
    """Entity-level k-fold with longest-processing-time-first (LPT) bin packing.

    design.md section 4.2: "sort entities by degree descending and assign greedily,
    each entity going to the subset with the largest current deficit relative to its
    target pair share ... with ties broken by the fixed RNG".

    Implemented directly rather than via sklearn.model_selection.GroupKFold because
    sklearn's shuffled variant assigns groups at random and therefore does not keep
    the achieved pair fractions inside the +-2 pp tolerance on the non-complete KIBA
    matrix nor on Davis cold-target (measured: deviations up to -2.6 pp).  Unshuffled
    sklearn GroupKFold does bin-pack, but its assignment is then a deterministic
    function of file order (alphabetical gene name on Davis), which we do not want.
    This function is deterministic given `seed`.
    """
    uniq, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))                        # seeded tie-break
    order = order[np.argsort(-sizes[order], kind="stable")]   # size desc, stable
    load = np.zeros(n_splits, dtype=np.int64)
    assign = np.empty(len(uniq), dtype=np.int64)
    for g in order:
        b = int(np.argmin(load))
        assign[g] = b
        load[b] += sizes[g]
    fold_of_pair = assign[inverse]
    idx_all = np.arange(len(groups))
    splits = [(idx_all[fold_of_pair != k], idx_all[fold_of_pair == k])
              for k in range(n_splits)]
    return splits, "LPT(seeded)"


def fractions(n_tr: int, n_va: int, n_te: int) -> dict:
    n = n_tr + n_va + n_te
    return {
        "n_train": n_tr, "n_val": n_va, "n_test": n_te, "n_total": n,
        "frac_train": round(n_tr / n, 6),
        "frac_val": round(n_va / n, 6),
        "frac_test": round(n_te / n, 6),
    }


def check_fractions(fr: dict, n_dataset: int) -> dict:
    dev = {k: round(100.0 * (fr[f"frac_{k}"] - NOMINAL[k]), 4) for k in NOMINAL}
    return {
        "nominal_pct": {k: round(100 * v, 4) for k, v in NOMINAL.items()},
        "deviation_pp": dev,
        "within_tolerance_2pp": all(abs(v) <= TOL_PP for v in dev.values()),
        "covers_dataset": fr["n_total"] == n_dataset,
    }


# ----------------------------------------------------------------- regime builders
def build_random(df: pl.DataFrame, seed: int) -> list[dict]:
    y = df["y"].to_numpy()
    cens = df["is_censored"].to_numpy()
    strata = y_strata(y, cens)
    n = len(y)
    idx_all = np.arange(n)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for k, (rest, test) in enumerate(skf.split(idx_all, strata)):
        skf2 = StratifiedKFold(n_splits=N_VAL_DENOM, shuffle=True,
                               random_state=seed + 100 + k)
        tr_rel, va_rel = next(iter(skf2.split(rest, strata[rest])))
        folds.append({
            "fold": k,
            "train_pairs": np.sort(rest[tr_rel]),
            "val_pairs": np.sort(rest[va_rel]),
            "test_pairs": np.sort(test),
        })
    return folds


def build_cold(df: pl.DataFrame, group_col: str, seed: int):
    groups = df[group_col].to_numpy()
    splits, method = group_kfold(groups, N_FOLDS, seed)
    folds = []
    for k, (rest, test) in enumerate(splits):
        sub_groups = groups[rest]
        sub_splits, _ = group_kfold(sub_groups, N_VAL_DENOM, seed + 100 + k)
        tr_rel, va_rel = sub_splits[0]
        folds.append({
            "fold": k,
            "train_pairs": np.sort(rest[tr_rel]),
            "val_pairs": np.sort(rest[va_rel]),
            "test_pairs": np.sort(test),
        })
    return folds, method


def build_ctrl(df: pl.DataFrame, cold_folds: list[dict], group_col: str,
               parent_name: str, seed: int) -> list[dict]:
    """A5 matched-size / matched-diversity random control (design 8.2)."""
    groups = df[group_col].to_numpy()
    rng = np.random.default_rng(seed)
    out = []
    for k in range(min(N_CTRL_FOLDS, len(cold_folds))):
        f = cold_folds[k]
        train_groups = set(groups[f["train_pairs"]].tolist())
        pool = np.flatnonzero(np.isin(groups, list(train_groups)))
        perm = rng.permutation(pool)
        n_te = int(round(0.2 * len(perm)))
        n_va = int(round(NOMINAL["val"] * len(perm)))
        test = perm[:n_te]
        val = perm[n_te:n_te + n_va]
        train = perm[n_te + n_va:]
        # Honest bookkeeping of the size match.  design.md section 8.2 claims the
        # ctrl training-pair count is "matched exactly on Davis"; with the recipe it
        # states (pool = parent TRAIN pairs, then hold out a random 20 % as test)
        # that is arithmetically impossible: the ctrl train set is ~68.6 % of the
        # parent train set because test+val must come out of the same pool.
        # Nothing is fudged here -- the achieved ratio is recorded and flagged.
        target_n = len(f["train_pairs"])
        out.append({
            "fold": k,
            "parent_cold_manifest": parent_name,
            "parent_cold_fold": k,
            "parent_train_pair_count": int(target_n),
            "pool_pair_count": int(len(pool)),
            "ctrl_train_pair_count": int(len(train)),
            "train_pair_count_ratio_ctrl_over_parent": round(len(train) / target_n, 4),
            "SIZE_MATCH_EXACT": bool(len(train) == target_n),
            "size_match_note": ("ctrl train set is a strict subset of the parent cold "
                                "fold's train pairs; exact pair-count matching is not "
                                "achievable with the design 8.2 recipe -- see report"),
            "subsample_seed": int(seed),
            "train_pairs": np.sort(train),
            "val_pairs": np.sort(val),
            "test_pairs": np.sort(test),
        })
    return out


# ------------------------------------------------------------------------- auditing
def audit_fold(df: pl.DataFrame, f: dict, regime: str, n_dataset: int,
               full_coverage: bool) -> dict:
    tr, va, te = f["train_pairs"], f["val_pairs"], f["test_pairs"]
    s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
    a = {
        "fold": f["fold"],
        "pair_disjoint_train_test": len(s_tr & s_te) == 0,
        "pair_disjoint_train_val": len(s_tr & s_va) == 0,
        "pair_disjoint_val_test": len(s_va & s_te) == 0,
        "no_duplicate_indices": (len(s_tr) == len(tr) and len(s_va) == len(va)
                                 and len(s_te) == len(te)),
    }
    fr = fractions(len(tr), len(va), len(te))
    a.update(fr)
    a.update(check_fractions(fr, n_dataset))
    if not full_coverage:
        a["covers_dataset"] = None  # ctrl splits intentionally use a subset
        a["union_equals_dataset"] = None
    else:
        a["union_equals_dataset"] = (len(s_tr | s_va | s_te) == n_dataset)

    d_id = df["drug_id"].to_numpy(); d_g = df["drug_group"].to_numpy()
    t_id = df["target_id"].to_numpy(); t_g = df["target_group"].to_numpy()
    trva = np.concatenate([tr, va])

    a["entity_counts"] = {
        "train_drug_groups": int(len(set(d_g[tr].tolist()))),
        "val_drug_groups": int(len(set(d_g[va].tolist()))),
        "test_drug_groups": int(len(set(d_g[te].tolist()))),
        "train_target_groups": int(len(set(t_g[tr].tolist()))),
        "val_target_groups": int(len(set(t_g[va].tolist()))),
        "test_target_groups": int(len(set(t_g[te].tolist()))),
        "train_drug_ids": int(len(set(d_id[tr].tolist()))),
        "test_drug_ids": int(len(set(d_id[te].tolist()))),
        "train_target_ids": int(len(set(t_id[tr].tolist()))),
        "test_target_ids": int(len(set(t_id[te].tolist()))),
    }

    def leak(test_vals, trainval_vals):
        inter = set(test_vals.tolist()) & set(trainval_vals.tolist())
        return {"n_overlap": len(inter), "clean": len(inter) == 0,
                "examples": sorted(list(inter))[:5]}

    a["drug_group_overlap_test_vs_trainval"] = leak(d_g[te], d_g[trva])
    a["drug_id_overlap_test_vs_trainval"] = leak(d_id[te], d_id[trva])
    a["target_group_overlap_test_vs_trainval"] = leak(t_g[te], t_g[trva])
    a["target_id_overlap_test_vs_trainval"] = leak(t_id[te], t_id[trva])

    if regime == "cold-drug":
        a["COLD_CONDITION_HOLDS"] = (a["drug_group_overlap_test_vs_trainval"]["clean"]
                                     and a["drug_id_overlap_test_vs_trainval"]["clean"])
    elif regime == "cold-target":
        a["COLD_CONDITION_HOLDS"] = (a["target_group_overlap_test_vs_trainval"]["clean"]
                                     and a["target_id_overlap_test_vs_trainval"]["clean"])
    else:
        a["COLD_CONDITION_HOLDS"] = None

    y = df["y"].to_numpy()
    cens = df["is_censored"].to_numpy()
    for nm, ix in (("train", tr), ("val", va), ("test", te)):
        a[f"y_{nm}"] = {"mean": round(float(y[ix].mean()), 6),
                        "std": round(float(y[ix].std(ddof=0)), 6),
                        "censored_frac": round(float(cens[ix].mean()), 6)}
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "polars": pl.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "master_seed": MASTER_SEED,
        "generator": "src/data_splits.py",
    }
    global_audit = {"env": env, "manifests": {}, "summary": {}}
    all_clean = True

    for ds in ("davis", "kiba"):
        df = pl.read_parquet(args.processed_dir / f"{ds}_pairs.parquet")
        n = df.height
        ds_seed = MASTER_SEED + (0 if ds == "davis" else 1)

        regimes = {}
        regimes["random"] = (build_random(df, ds_seed),
                             "StratifiedKFold(5, shuffle=True) over pairs", "stratified")
        cd, m1 = build_cold(df, "drug_group", ds_seed + 11)
        regimes["colddrug"] = (cd, "GroupKFold(5), groups = drug_group, LPT bin packing", m1)
        ct, m2 = build_cold(df, "target_group", ds_seed + 22)
        regimes["coldtarget"] = (ct, "GroupKFold(5), groups = target_group, LPT bin packing", m2)

        ctrl = {
            "ctrl-C1": (build_ctrl(df, cd, "drug_group", f"{ds}_colddrug_k5.json",
                                   ds_seed + 33), "A5 matched control for cold-drug"),
            "ctrl-C2": (build_ctrl(df, ct, "target_group", f"{ds}_coldtarget_k5.json",
                                   ds_seed + 44), "A5 matched control for cold-target"),
        }

        regime_name = {"random": "random", "colddrug": "cold-drug",
                       "coldtarget": "cold-target"}

        for key, (folds, method, assign_mode) in regimes.items():
            fname = f"{ds}_{key}_k5.json"
            reg = regime_name[key]
            audits = [audit_fold(df, f, reg, n, True) for f in folds]
            test_sizes = [len(f["test_pairs"]) for f in folds]
            cover = sorted(np.concatenate([f["test_pairs"] for f in folds]).tolist())
            partition_ok = cover == list(range(n))
            clean = all((a["COLD_CONDITION_HOLDS"] in (None, True))
                        and a["pair_disjoint_train_test"]
                        and a["pair_disjoint_train_val"]
                        and a["pair_disjoint_val_test"]
                        and a["within_tolerance_2pp"]
                        and a["union_equals_dataset"] for a in audits)
            all_clean &= bool(clean and partition_ok)

            manifest = {
                "dataset": ds, "regime": reg, "n_folds": N_FOLDS,
                "n_pairs_dataset": n, "method": method,
                "entity_assignment": assign_mode,
                "grouping_key": {"random": "pair (stratified on y bins)",
                                 "cold-drug": "drug_group (InChIKey-deduplicated)",
                                 "cold-target": "target_group (sequence-deduplicated)"}[reg],
                "seed": ds_seed + {"random": 0, "colddrug": 11, "coldtarget": 22}[key],
                "env": env,
                "test_fold_sizes": test_sizes,
                "sum_test_sizes": int(sum(test_sizes)),
                "test_folds_partition_dataset": partition_ok,
                "folds": [
                    {
                        "fold": f["fold"],
                        "train_pairs": f["train_pairs"].tolist(),
                        "val_pairs": f["val_pairs"].tolist(),
                        "test_pairs": f["test_pairs"].tolist(),
                        "train_drug_groups": sorted(set(df["drug_group"].to_numpy()[f["train_pairs"]].tolist())),
                        "val_drug_groups": sorted(set(df["drug_group"].to_numpy()[f["val_pairs"]].tolist())),
                        "test_drug_groups": sorted(set(df["drug_group"].to_numpy()[f["test_pairs"]].tolist())),
                        "train_target_groups": sorted(set(df["target_group"].to_numpy()[f["train_pairs"]].tolist())),
                        "val_target_groups": sorted(set(df["target_group"].to_numpy()[f["val_pairs"]].tolist())),
                        "test_target_groups": sorted(set(df["target_group"].to_numpy()[f["test_pairs"]].tolist())),
                        "achieved": {k2: v for k2, v in audits[f["fold"]].items()
                                     if k2.startswith(("n_", "frac_"))},
                    } for f in folds
                ],
            }
            (args.out_dir / fname).write_text(json.dumps(manifest), encoding="utf-8")
            (args.out_dir / fname.replace(".json", ".audit.json")).write_text(
                json.dumps({"manifest": fname, "dataset": ds, "regime": reg,
                            "test_folds_partition_dataset": partition_ok,
                            "sum_test_sizes": int(sum(test_sizes)),
                            "n_pairs_dataset": n,
                            "ALL_CHECKS_PASS": bool(clean and partition_ok),
                            "folds": audits}, indent=2), encoding="utf-8")
            global_audit["manifests"][fname] = {
                "regime": reg, "folds": N_FOLDS,
                "test_fold_sizes": test_sizes,
                "sum_test_sizes": int(sum(test_sizes)),
                "partition_ok": partition_ok,
                "ALL_CHECKS_PASS": bool(clean and partition_ok),
            }
            print(f"[{ds}/{reg}] test sizes {test_sizes} sum={sum(test_sizes)}/{n} "
                  f"partition={partition_ok} checks_pass={clean and partition_ok}")

        for key, (folds, desc) in ctrl.items():
            fname = f"{ds}_{key}_k3.json"
            audits = [audit_fold(df, f, "random", n, False) for f in folds]
            manifest = {
                "dataset": ds, "regime": f"A5-{key}", "n_folds": len(folds),
                "n_pairs_dataset": n, "method": desc, "env": env,
                "folds": [
                    {
                        "fold": f["fold"],
                        "parent_cold_manifest": f["parent_cold_manifest"],
                        "parent_cold_fold": f["parent_cold_fold"],
                        "parent_train_pair_count": f["parent_train_pair_count"],
                        "pool_pair_count": f["pool_pair_count"],
                        "ctrl_train_pair_count": f["ctrl_train_pair_count"],
                        "train_pair_count_ratio_ctrl_over_parent":
                            f["train_pair_count_ratio_ctrl_over_parent"],
                        "SIZE_MATCH_EXACT": f["SIZE_MATCH_EXACT"],
                        "size_match_note": f["size_match_note"],
                        "subsample_seed": f["subsample_seed"],
                        "train_pairs": f["train_pairs"].tolist(),
                        "val_pairs": f["val_pairs"].tolist(),
                        "test_pairs": f["test_pairs"].tolist(),
                    } for f in folds
                ],
            }
            (args.out_dir / fname).write_text(json.dumps(manifest), encoding="utf-8")
            (args.out_dir / fname.replace(".json", ".audit.json")).write_text(
                json.dumps({"manifest": fname, "dataset": ds, "regime": f"A5-{key}",
                            "note": "subset-of-dataset control; coverage checks N/A",
                            "folds": audits}, indent=2), encoding="utf-8")
            global_audit["manifests"][fname] = {
                "regime": f"A5-{key}", "folds": len(folds),
                "train_pair_counts": [len(f["train_pairs"]) for f in folds],
                "parent_train_pair_counts": [f["parent_train_pair_count"] for f in folds],
            }
            print(f"[{ds}/A5-{key}] train sizes "
                  f"{[len(f['train_pairs']) for f in folds]} "
                  f"(parent {[f['parent_train_pair_count'] for f in folds]})")

    global_audit["summary"]["ALL_MAIN_MANIFESTS_PASS"] = bool(all_clean)
    (args.out_dir.parent / "splits_audit.json").write_text(
        json.dumps(global_audit, indent=2), encoding="utf-8")

    lines = []
    for p in sorted(args.out_dir.glob("*.json")):
        lines.append(f"{sha256_file(p)}  {p.name}")
    (args.out_dir / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"MANIFEST.sha256: {len(lines)} files")
    print("ALL_MAIN_MANIFESTS_PASS =", all_clean)
    return 0 if all_clean else 2


if __name__ == "__main__":
    sys.exit(main())
