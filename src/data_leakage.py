"""
data_leakage.py -- DESCRIPTIVE train/test proximity characterisation (curator copy).

NOTE ON THE FILE NAME: this was written as `src/leakage_descriptive.py` (the name
design.md section 12 hand-off 3 uses).  While this curation pass was running another
agent wrote its own `src/leakage_descriptive.py` over it.  This file is the
curator's version under a non-colliding name; the numbers currently in
`results/leakage_descriptive.csv`, `results/leakage_nn_values.parquet` and
`results/figures/eda_similarity_ecdf.png` were produced by THIS file.
The orchestrator must decide which implementation is authoritative.

Protocol source: design.md section 5.3.  SCOPE LOCK: descriptive only.
No model is involved, no performance is read, and NO relation between similarity and
performance is computed or implied here (design 5.2).

Quantities, per (dataset x regime x fold):
  drug side   : ECFP4 (Morgan r=2, 2048 bit, RDKit) Tanimoto of every TEST drug to
                every TRAIN drug; nearest-neighbour value kept, plus the full
                distribution; threshold reported at Tanimoto >= 0.50
  target side : global Needleman-Wunsch identity (Biopython PairwiseAligner,
                BLOSUM62, open -10 / extend -0.5) of every TEST target to every
                TRAIN target; threshold at identity >= 50 %
  reference   : the same statistics for train<->train and test<->test
  mirroring   : fraction of TEST PAIRS whose drug AND target both have a
                high-similarity training neighbour (design 5.3)

Similarity is computed over the DEDUPLICATED entity groups (drug_group /
target_group), which are the units the splits group on.  Full square matrices are
cached to .npy so nothing is recomputed.

Two identity conventions are cached, because papers differ:
  identity_alnlen = n_identical / alignment_length      (EMBOSS needle convention)
  identity_minlen = n_identical / min(len_a, len_b)
The reported statistics use identity_alnlen.

Measured runtime: Davis 71,631 alignments in 73 s; KIBA 26,106 in 29 s (8 procs).

Usage:
  python -I data_leakage.py --processed-dir ... --splits-dir ... \
         --out-dir <results> --cache-dir <processed> [--workers 8] [--skip-identity]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

warnings.filterwarnings("ignore")

TANIMOTO_THRESHOLD = 0.50
IDENTITY_THRESHOLD = 50.0

_SEQS: list[str] = []
_ALIGNER = None


def _init_worker(seqs):
    global _SEQS, _ALIGNER
    from Bio import Align
    from Bio.Align import substitution_matrices

    _SEQS = seqs
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -10.0
    al.extend_gap_score = -0.5
    _ALIGNER = al


def _row_identities(i: int):
    """identity of seq i against seqs j>i, both conventions."""
    n = len(_SEQS)
    out_aln = np.zeros(n, dtype=np.float32)
    out_min = np.zeros(n, dtype=np.float32)
    a = _SEQS[i]
    for j in range(i + 1, n):
        b = _SEQS[j]
        aln = _ALIGNER.align(a, b)[0]
        s1, s2 = str(aln[0]), str(aln[1])
        ident = 0
        for x, y in zip(s1, s2):
            if x == y and x != "-":
                ident += 1
        out_aln[j] = 100.0 * ident / len(s1)
        out_min[j] = 100.0 * ident / min(len(a), len(b))
    return i, out_aln, out_min


def tanimoto_matrix(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    n = len(fps)
    M = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        M[i, :] = np.asarray(sims, dtype=np.float32)
    return M


def identity_matrices(seqs: list[str], workers: int):
    n = len(seqs)
    A = np.zeros((n, n), dtype=np.float32)
    B = np.zeros((n, n), dtype=np.float32)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(seqs,)) as ex:
        for done, (i, ra, rm) in enumerate(ex.map(_row_identities, range(n), chunksize=4)):
            A[i, :] = ra
            B[i, :] = rm
            if done % 50 == 0:
                print(f"    row {done}/{n}  {time.perf_counter()-t0:.0f}s", flush=True)
    A = np.maximum(A, A.T)
    B = np.maximum(B, B.T)
    np.fill_diagonal(A, 100.0)
    np.fill_diagonal(B, 100.0)
    print(f"    identity matrix {n}x{n} in {time.perf_counter()-t0:.0f}s", flush=True)
    return A, B


def nn_stats(M: np.ndarray, rows: np.ndarray, cols: np.ndarray, thr: float,
             label: str, exclude_self: bool):
    """Nearest-neighbour value of each `row` entity among the `col` entities.

    exclude_self=False for the test-vs-train distributions: under the RANDOM regime a
    test entity genuinely *is* a training entity, so its nearest training neighbour is
    itself at similarity 1.0 / identity 100 %.  That is the phenomenon design 5.3 is
    measuring, not an artefact, and must not be masked.
    exclude_self=True only for the train-vs-train and test-vs-test reference curves,
    where self-similarity would make every value 1.0 by definition.
    """
    empty = np.array([], dtype=np.float32)
    if len(rows) == 0 or len(cols) == 0:
        return {f"{label}_n": 0}, empty
    sub = M[np.ix_(rows, cols)].astype(np.float64, copy=True)
    if exclude_self:
        inter = np.intersect1d(rows, cols)
        if inter.size:
            rpos = {v: k for k, v in enumerate(rows.tolist())}
            cpos = {v: k for k, v in enumerate(cols.tolist())}
            for v in inter.tolist():
                sub[rpos[v], cpos[v]] = -np.inf
    nn = sub.max(axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return {f"{label}_n": 0}, empty
    return {
        f"{label}_n": int(nn.size),
        f"{label}_nn_min": round(float(nn.min()), 4),
        f"{label}_nn_p25": round(float(np.percentile(nn, 25)), 4),
        f"{label}_nn_median": round(float(np.median(nn)), 4),
        f"{label}_nn_mean": round(float(nn.mean()), 4),
        f"{label}_nn_p75": round(float(np.percentile(nn, 75)), 4),
        f"{label}_nn_max": round(float(nn.max()), 4),
        f"{label}_pct_ge_thr": round(100.0 * float((nn >= thr).mean()), 3),
        f"{label}_thr": thr,
    }, nn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--splits-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-identity", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    rows_out = []
    nn_dump = []

    for ds in ("davis", "kiba"):
        pairs = pl.read_parquet(args.processed_dir / f"{ds}_pairs.parquet")
        drugs = pl.read_parquet(args.processed_dir / f"{ds}_drugs.parquet")
        targets = pl.read_parquet(args.processed_dir / f"{ds}_targets.parquet")

        du = drugs.unique(subset=["drug_group"], keep="first").sort("drug_group")
        tu = targets.unique(subset=["target_group"], keep="first").sort("target_group")
        dg_list = du["drug_group"].to_list()
        tg_list = tu["target_group"].to_list()
        dg_pos = {g: i for i, g in enumerate(dg_list)}
        tg_pos = {g: i for i, g in enumerate(tg_list)}

        tp = args.cache_dir / f"{ds}_drug_tanimoto_ecfp4.npy"
        if tp.exists():
            T = np.load(tp)
        else:
            print(f"[{ds}] Tanimoto over {len(dg_list)} drug groups ...", flush=True)
            T = tanimoto_matrix(du["smiles_canonical"].to_list())
            np.save(tp, T)
        assert T.shape == (len(dg_list), len(dg_list))

        ip = args.cache_dir / f"{ds}_target_identity_alnlen.npy"
        ip2 = args.cache_dir / f"{ds}_target_identity_minlen.npy"
        I = None
        if ip.exists():
            I = np.load(ip)
        elif not args.skip_identity:
            print(f"[{ds}] global alignments over {len(tg_list)} target groups "
                  f"({len(tg_list)*(len(tg_list)-1)//2} alignments) ...", flush=True)
            I, I2 = identity_matrices(tu["sequence"].to_list(), args.workers)
            np.save(ip, I)
            np.save(ip2, I2)

        d_grp_of_pair = pairs["drug_group"].to_numpy()
        t_grp_of_pair = pairs["target_group"].to_numpy()

        for regime, fname in (("random", f"{ds}_random_k5.json"),
                              ("cold-drug", f"{ds}_colddrug_k5.json"),
                              ("cold-target", f"{ds}_coldtarget_k5.json")):
            man = json.loads((args.splits_dir / fname).read_text())
            for fo in man["folds"]:
                k = fo["fold"]
                tr_d = np.array([dg_pos[g] for g in fo["train_drug_groups"]])
                te_d = np.array([dg_pos[g] for g in fo["test_drug_groups"]])
                tr_t = np.array([tg_pos[g] for g in fo["train_target_groups"]])
                te_t = np.array([tg_pos[g] for g in fo["test_target_groups"]])

                row = {"dataset": ds, "regime": regime, "fold": k,
                       "n_train_drug_groups": len(tr_d),
                       "n_test_drug_groups": len(te_d),
                       "n_train_target_groups": len(tr_t),
                       "n_test_target_groups": len(te_t)}

                for lbl, r, c, ex in (("drug_test_vs_train", te_d, tr_d, False),
                                      ("drug_train_vs_train", tr_d, tr_d, True),
                                      ("drug_test_vs_test", te_d, te_d, True)):
                    st, nn = nn_stats(T, r, c, TANIMOTO_THRESHOLD, lbl, ex)
                    row.update(st)
                    if lbl == "drug_test_vs_train":
                        for v in nn.tolist():
                            nn_dump.append({"dataset": ds, "regime": regime, "fold": k,
                                            "side": "drug", "metric": "tanimoto_ecfp4",
                                            "nn_value": v})

                if I is not None:
                    for lbl, r, c, ex in (("target_test_vs_train", te_t, tr_t, False),
                                          ("target_train_vs_train", tr_t, tr_t, True),
                                          ("target_test_vs_test", te_t, te_t, True)):
                        st, nn = nn_stats(I, r, c, IDENTITY_THRESHOLD, lbl, ex)
                        row.update(st)
                        if lbl == "target_test_vs_train":
                            for v in nn.tolist():
                                nn_dump.append({"dataset": ds, "regime": regime,
                                                "fold": k, "side": "target",
                                                "metric": "identity_pct_alnlen",
                                                "nn_value": v})

                    te_pairs = np.asarray(fo["test_pairs"])
                    d_nn = np.full(len(dg_list), -1.0, dtype=np.float32)
                    d_nn[te_d] = T[np.ix_(te_d, tr_d)].max(axis=1)
                    t_nn = np.full(len(tg_list), -1.0, dtype=np.float32)
                    t_nn[te_t] = I[np.ix_(te_t, tr_t)].max(axis=1)
                    pd_ = np.array([d_nn[dg_pos[g]] for g in d_grp_of_pair[te_pairs]])
                    pt_ = np.array([t_nn[tg_pos[g]] for g in t_grp_of_pair[te_pairs]])
                    hi_d = pd_ >= TANIMOTO_THRESHOLD
                    hi_t = pt_ >= IDENTITY_THRESHOLD
                    row.update({
                        "n_test_pairs": int(len(te_pairs)),
                        "pct_test_pairs_drug_nn_ge_thr": round(100 * float(hi_d.mean()), 3),
                        "pct_test_pairs_target_nn_ge_thr": round(100 * float(hi_t.mean()), 3),
                        "pct_test_pairs_BOTH_ge_thr": round(100 * float((hi_d & hi_t).mean()), 3),
                    })
                rows_out.append(row)
                print(f"  [{ds}/{regime}/f{k}] drug NN med="
                      f"{row.get('drug_test_vs_train_nn_median')} "
                      f"%>=0.5={row.get('drug_test_vs_train_pct_ge_thr')} | "
                      f"target NN med={row.get('target_test_vs_train_nn_median')} "
                      f"%>=50={row.get('target_test_vs_train_pct_ge_thr')}", flush=True)

    df = pl.DataFrame(rows_out, infer_schema_length=None)
    df.write_csv(args.out_dir / "leakage_descriptive.csv")
    pl.DataFrame(nn_dump).write_parquet(
        args.out_dir / "leakage_nn_values.parquet", compression="zstd")
    print("wrote", args.out_dir / "leakage_descriptive.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
