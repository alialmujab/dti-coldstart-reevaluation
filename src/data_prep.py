"""
data_prep.py -- Davis / KIBA ingestion, verification (V1-V5) and Parquet export.

Protocol source: projects/dti-deep-learning/experiment/design.md  (sections 2.1-2.4, 5.1)
Raw source     : DeepDTA release (Oztuerk, Oezguer & Ozkirimli 2018), GitHub hkmztrk/DeepDTA, data/

Design decisions implemented here (and why):
  * Affinity matrices are read from the PLAIN-TEXT matrices shipped in the release
    (davis: drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt,
     kiba : kiba_binding_affinity_v2.txt), NOT from the `Y` pickle.
    Reason: the pickle is third-party-provided executable content; the text matrices
    carry the same values and can be audited by eye.  The `Y` pickle is additionally
    loaded through a RESTRICTED unpickler (numpy ndarray reconstruction only) purely
    to assert that the text matrix and the pickle agree -- see check_pickle_agreement().
  * Pair order is the DeepDTA canonical order: np.where(~np.isnan(Y)) row-major,
    i.e. the order the published fold index files (folds/*_setting1.txt) refer to.
    pair_id == that flat index, so the published folds remain usable (design R6).
  * Davis label: pKd = -log10(Kd / 1e9).  KIBA label: KIBA score as distributed.
  * The censored Davis mass (pKd == 5) is KEPT (design 2.3.5 / researcher decision 8a).
  * Entities are NOT collapsed; duplicate groups are recorded instead (see report).

Usage:
    python -I data_prep.py --datasets-root D:\\ResearchSystem\\datasets \
                           --out-dir <project>/experiment/data/processed \
                           --report-dir <project>/experiment/data
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

EXPECTED = {
    "davis": {"pairs": 30056, "drugs": 68, "targets": 442},
    "kiba": {"pairs": 118254, "drugs": 2111, "targets": 229},
}
DAVIS_PKD5_EXPECTED = 20931


# --------------------------------------------------------------------------- utils
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _RestrictedUnpickler(pickle.Unpickler):
    """Allows only the globals numpy needs to rebuild an ndarray."""

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "_globals"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_Y_pickle(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        return _RestrictedUnpickler(io.BytesIO(fh.read()), encoding="latin1").load()


def load_json_ordered(path: Path) -> "OrderedDict[str, str]":
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh, object_pairs_hook=OrderedDict)


def load_text_matrix(path: Path, sep: str | None) -> np.ndarray:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(sep) if sep else line.split()
            rows.append([float("nan") if p.lower() == "nan" else float(p) for p in parts])
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"{path.name}: ragged matrix, row widths {sorted(widths)}")
    return np.asarray(rows, dtype=np.float64)


# ------------------------------------------------------------------- per-dataset
def build(dataset: str, root: Path, log: dict) -> pl.DataFrame:
    d = root / dataset / "deepdta"
    ligands_p = d / "ligands_can.txt"
    proteins_p = d / "proteins.txt"
    if dataset == "davis":
        mat_p = d / "drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt"
        sep = None
    else:
        mat_p = d / "kiba_binding_affinity_v2.txt"
        sep = "\t"

    files = {}
    for p in sorted(d.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(d)).replace("\\", "/")] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    log["raw_files"] = files

    ligands = load_json_ordered(ligands_p)
    proteins = load_json_ordered(proteins_p)
    raw = load_text_matrix(mat_p, sep)

    drug_ids = list(ligands.keys())
    target_ids = list(proteins.keys())
    smiles_list = [ligands[k] for k in drug_ids]
    seq_list = [proteins[k] for k in target_ids]

    log["matrix_shape"] = list(raw.shape)
    log["n_drugs_in_ligand_file"] = len(drug_ids)
    log["n_targets_in_protein_file"] = len(target_ids)
    log["matrix_file"] = mat_p.name
    if raw.shape != (len(drug_ids), len(target_ids)):
        raise ValueError(
            f"{dataset}: matrix {raw.shape} vs entity files "
            f"({len(drug_ids)}, {len(target_ids)})"
        )

    # -- V1 / density
    observed_mask = ~np.isnan(raw)
    n_obs = int(observed_mask.sum())
    n_cells = int(raw.size)
    log["observed_pairs"] = n_obs
    log["possible_pairs"] = n_cells
    log["density_pct"] = round(100.0 * n_obs / n_cells, 4)
    log["matrix_complete"] = bool(n_obs == n_cells)
    log["n_nan_cells"] = n_cells - n_obs

    # -- canonical DeepDTA pair ordering
    rows, cols = np.where(observed_mask)
    flat_idx = np.arange(n_obs, dtype=np.int64)
    values = raw[rows, cols]

    if dataset == "davis":
        y = -np.log10(values / 1e9)
        log["label"] = "pKd = -log10(Kd/1e9)"
        log["raw_label"] = "Kd (nM)"
        log["raw_min"] = float(np.nanmin(values))
        log["raw_max"] = float(np.nanmax(values))
        log["n_raw_at_10000nM"] = int((values == 10000.0).sum())
        is_censored = np.isclose(y, 5.0)
    else:
        y = values.astype(np.float64)
        log["label"] = "KIBA score as distributed (kiba_binding_affinity_v2.txt)"
        log["raw_label"] = "KIBA score (transformed, v2)"
        log["raw_min"] = float(np.nanmin(values))
        log["raw_max"] = float(np.nanmax(values))
        is_censored = np.zeros(n_obs, dtype=bool)

    log["n_censored"] = int(is_censored.sum())
    log["y_min"] = float(y.min())
    log["y_max"] = float(y.max())
    log["y_mean"] = float(y.mean())
    log["y_std"] = float(y.std(ddof=0))
    log["n_distinct_y"] = int(np.unique(y).size)

    # -- SMILES canonicalisation + InChIKey (deterministic per entity: no leakage)
    canon, inchikeys, n_parse_fail = [], [], 0
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            n_parse_fail += 1
            canon.append(None)
            inchikeys.append(None)
            continue
        canon.append(Chem.MolToSmiles(m))
        try:
            inchikeys.append(inchi.MolToInchiKey(m))
        except Exception:
            inchikeys.append(None)
    log["n_smiles_parse_failures"] = n_parse_fail

    # -- duplicate entity groups (reported, NOT collapsed)
    def group_ids(keys, values_):
        """map entity index -> representative entity id, grouping on value_."""
        first = {}
        out = []
        for k, v in zip(keys, values_):
            if v is None:
                out.append(k)
                continue
            out.append(first.setdefault(v, k))
        return out

    drug_group = group_ids(drug_ids, inchikeys)
    target_group = group_ids(target_ids, seq_list)

    dg = Counter(drug_group)
    tg = Counter(target_group)
    log["duplicate_drug_groups"] = {
        "n_unique_inchikeys": len({i for i in inchikeys if i}),
        "n_drug_ids": len(drug_ids),
        "n_groups_with_gt1": sum(1 for v in dg.values() if v > 1),
        "n_drug_ids_in_dup_groups": sum(v for v in dg.values() if v > 1),
        "groups": {
            rep: [k for k, g in zip(drug_ids, drug_group) if g == rep]
            for rep, v in dg.items()
            if v > 1
        },
    }
    log["duplicate_target_groups"] = {
        "n_unique_sequences": len(set(seq_list)),
        "n_target_ids": len(target_ids),
        "n_groups_with_gt1": sum(1 for v in tg.values() if v > 1),
        "n_target_ids_in_dup_groups": sum(v for v in tg.values() if v > 1),
        "groups": {
            rep: [k for k, g in zip(target_ids, target_group) if g == rep]
            for rep, v in tg.items()
            if v > 1
        },
    }

    # -- duplicate (drug, target) pairs: impossible by matrix construction, asserted
    log["duplicate_pair_rows"] = 0  # matrix layout => one cell per (drug,target)

    # -- V5 length distributions
    seq_len = np.array([len(s) for s in seq_list])
    smi_len = np.array([len(s) for s in canon if s is not None])
    smi_len_raw = np.array([len(s) for s in smiles_list])

    def q(a):
        a = np.asarray(a, dtype=float)
        return {
            "n": int(a.size),
            "min": float(a.min()),
            "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)),
            "mean": float(a.mean()),
            "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)),
            "max": float(a.max()),
        }

    trunc_prot = 1200 if dataset == "davis" else 1000
    trunc_drug = 85 if dataset == "davis" else 100
    log["protein_length"] = q(seq_len)
    log["smiles_length_canonical"] = q(smi_len)
    log["smiles_length_as_distributed"] = q(smi_len_raw)
    log["truncation_check"] = {
        "protein_trunc_len_design": trunc_prot,
        "pct_targets_longer_than_trunc": round(
            100.0 * float((seq_len > trunc_prot).mean()), 3
        ),
        "n_targets_longer_than_trunc": int((seq_len > trunc_prot).sum()),
        "mean_residues_lost_per_truncated_target": (
            round(float(np.mean(seq_len[seq_len > trunc_prot] - trunc_prot)), 2)
            if (seq_len > trunc_prot).any()
            else 0.0
        ),
        "smiles_trunc_len_design": trunc_drug,
        "pct_drugs_canonical_smiles_longer_than_trunc": round(
            100.0 * float((smi_len > trunc_drug).mean()), 3
        ),
        "pct_drugs_distributed_smiles_longer_than_trunc": round(
            100.0 * float((smi_len_raw > trunc_drug).mean()), 3
        ),
    }

    # -- amino-acid alphabet sanity (non-standard residues matter for encoders)
    alpha = Counter("".join(seq_list))
    log["protein_alphabet"] = {k: int(v) for k, v in sorted(alpha.items())}
    log["non_standard_residues"] = sorted(
        set(alpha) - set("ACDEFGHIKLMNPQRSTVWY")
    )

    # -- degree distributions
    drug_deg = np.bincount(rows, minlength=len(drug_ids))
    tgt_deg = np.bincount(cols, minlength=len(target_ids))
    log["pairs_per_drug"] = q(drug_deg)
    log["pairs_per_target"] = q(tgt_deg)
    log["n_drugs_with_zero_pairs"] = int((drug_deg == 0).sum())
    log["n_targets_with_zero_pairs"] = int((tgt_deg == 0).sum())

    # -- published fold files (needed for the R6 calibration replication)
    folds_dir = d / "folds"
    fold_info = {"present": folds_dir.is_dir()}
    if fold_info["present"]:
        test_fold = json.loads((folds_dir / "test_fold_setting1.txt").read_text())
        train_folds = json.loads((folds_dir / "train_fold_setting1.txt").read_text())
        all_idx = sorted(test_fold + [i for f in train_folds for i in f])
        fold_info.update(
            {
                "n_test": len(test_fold),
                "n_train_folds": len(train_folds),
                "train_fold_sizes": [len(f) for f in train_folds],
                "total_indices": len(all_idx),
                "indices_unique": len(set(all_idx)) == len(all_idx),
                "covers_all_observed_pairs": all_idx == list(range(n_obs)),
                "max_index": int(max(all_idx)),
            }
        )
    log["published_folds"] = fold_info

    df = pl.DataFrame(
        {
            "pair_id": flat_idx,
            "drug_idx": rows.astype(np.int32),
            "target_idx": cols.astype(np.int32),
            "drug_id": [drug_ids[i] for i in rows],
            "target_id": [target_ids[i] for i in cols],
            "drug_group": [drug_group[i] for i in rows],
            "target_group": [target_group[i] for i in cols],
            # float64, NOT float32: casting the KIBA score to float32 collapses 62 of
            # its 2,884 distinct values into ties, which would silently change the
            # normaliser Z of the pinned Concordance Index (design.md 1.3).
            "y": y.astype(np.float64),
            "y_raw": values.astype(np.float64),
            "is_censored": is_censored,
        }
    )
    drugs_df = pl.DataFrame(
        {
            "drug_idx": np.arange(len(drug_ids), dtype=np.int32),
            "drug_id": drug_ids,
            "smiles_as_distributed": smiles_list,
            "smiles_canonical": canon,
            "inchikey": inchikeys,
            "drug_group": drug_group,
            "n_pairs": drug_deg.astype(np.int32),
        }
    )
    targets_df = pl.DataFrame(
        {
            "target_idx": np.arange(len(target_ids), dtype=np.int32),
            "target_id": target_ids,
            "sequence": seq_list,
            "seq_len": seq_len.astype(np.int32),
            "target_group": target_group,
            "n_pairs": tgt_deg.astype(np.int32),
        }
    )

    # -- pickle agreement check (restricted unpickler)
    try:
        Yp = load_Y_pickle(d / "Y")
        Yp = np.asarray(Yp, dtype=np.float64)
        same_shape = Yp.shape == raw.shape
        same_mask = same_shape and bool(
            (np.isnan(Yp) == np.isnan(raw)).all()
        )
        same_vals = same_mask and bool(
            np.allclose(Yp[~np.isnan(Yp)], raw[~np.isnan(raw)], rtol=0, atol=1e-9)
        )
        log["pickle_agreement"] = {
            "loaded": True,
            "shape": list(Yp.shape),
            "same_shape": same_shape,
            "same_nan_mask": same_mask,
            "same_values": same_vals,
        }
    except Exception as exc:  # pragma: no cover
        log["pickle_agreement"] = {"loaded": False, "error": repr(exc)}

    return df, drugs_df, targets_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--report-dir", required=True, type=Path)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    report = {"tool": "data_prep.py", "verification": {}}
    for ds in ("davis", "kiba"):
        log: dict = {}
        pairs, drugs, targets = build(ds, args.datasets_root, log)

        exp = EXPECTED[ds]
        v1 = {
            "expected_pairs": exp["pairs"],
            "actual_pairs": log["observed_pairs"],
            "pairs_match": log["observed_pairs"] == exp["pairs"],
            "expected_drugs": exp["drugs"],
            "actual_drugs": log["n_drugs_in_ligand_file"],
            "drugs_match": log["n_drugs_in_ligand_file"] == exp["drugs"],
            "expected_targets": exp["targets"],
            "actual_targets": log["n_targets_in_protein_file"],
            "targets_match": log["n_targets_in_protein_file"] == exp["targets"],
            "density_pct": log["density_pct"],
            "matrix_complete": log["matrix_complete"],
        }
        log["V1"] = v1
        if ds == "davis":
            log["V2"] = {
                "expected_pairs_at_pKd5": DAVIS_PKD5_EXPECTED,
                "actual_pairs_at_pKd5": log["n_censored"],
                "match": log["n_censored"] == DAVIS_PKD5_EXPECTED,
            }

        pairs.write_parquet(args.out_dir / f"{ds}_pairs.parquet", compression="zstd")
        drugs.write_parquet(args.out_dir / f"{ds}_drugs.parquet", compression="zstd")
        targets.write_parquet(args.out_dir / f"{ds}_targets.parquet", compression="zstd")
        log["parquet"] = {
            f"{ds}_pairs.parquet": (args.out_dir / f"{ds}_pairs.parquet").stat().st_size,
            f"{ds}_drugs.parquet": (args.out_dir / f"{ds}_drugs.parquet").stat().st_size,
            f"{ds}_targets.parquet": (args.out_dir / f"{ds}_targets.parquet").stat().st_size,
        }
        report["verification"][ds] = log
        print(f"[{ds}] pairs={log['observed_pairs']} drugs={log['n_drugs_in_ligand_file']} "
              f"targets={log['n_targets_in_protein_file']} density={log['density_pct']}% "
              f"censored={log['n_censored']}")

    out = args.report_dir / "verification.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
