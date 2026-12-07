"""
data.py -- dataset loading, split-manifest loading, featurisation and batching.

Implements design.md:
  * 2.x   reads ONLY the processed Parquet written by data_prep.py (dataset-curator)
  * 4.4   split manifests are LOADED, never regenerated. The manifests on disk are
          produced by `data_splits.py` (dataset-curator), which is the single
          authority for them; this module only reads `data/splits/*.json`, verifies
          them against `data/splits/MANIFEST.sha256`, and returns the path + SHA-256
          so every run can stamp them into config.json. THERE IS NO SECOND SPLIT
          GENERATOR in this repository: two generators would silently break the
          "folds identical across all settings" guarantee that every paired
          statistic in design 7 rests on.
  * 5.1   the fixed order of operations. Concretely:
            - entity-deterministic transforms (ECFP4, AAC, molecular graph, character
              encoding) carry no leakage risk and are cached globally;
            - the SMILES / amino-acid CHARACTER VOCABULARY is built from the TRAINING
              FOLD ONLY, with <pad>=0 and <unk>=1 for anything unseen (the classic
              small leak design 5.1 calls out explicitly);
            - AAC standardisation (mu, sigma) is fit on TRAINING ROWS ONLY.
  * 3(c)  truncation lengths: Davis 85 / 1200, KIBA 100 / 1000 (from config.yaml)
  * 9.3-4 the GraphDTA molecular-graph cache is a HARD REQUIREMENT, not an
          optimisation: graphs for all 2,111 KIBA molecules are built once and
          memory-mapped from experiment/cache/, then assembled per batch by index.

Entity features are stored PER ENTITY (68/2111 drugs, 442/229 targets) and gathered
per batch, so the 118k x 2068 per-pair matrix is never materialised for the neural
settings (design 9.5 RAM note).

Three measured encoding facts, enforced here (dataset-curator, 2026-12-06):
  * the label `y` is kept in float64 ALL THE WAY to the metrics. Casting KIBA to
    float32 merges 62 of its 2,884 distinct values into ties, which silently changes
    the denominator Z of the pinned CI definition (design 1.3) and makes our numbers
    incomparable. Only the GPU loss sees a float32/bf16 copy.
  * SMILES are CANONICALISED BEFORE TRUNCATION: on Davis 4.41 % of the distributed
    SMILES exceed 85 characters but 0 % of the canonical ones do.
  * truncation is not free and the cost is logged per run: at 1200 residues 13.80 %
    of Davis targets are truncated (61/442, mean 260.6 residues lost); at 1000
    residues 19.21 % of KIBA targets are (44/229, mean 377.3). `truncation_stats()`
    writes those actual numbers into every run's metrics.json for the limitations
    section.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

import utils
from utils import CFG, repo_path, sha256_file

AA_ORDER = CFG["features"]["aac_order"]
PAD = int(CFG["features"]["vocab"]["pad_token"])
UNK = int(CFG["features"]["vocab"]["unk_token"])


# ============================================================================ bundle
@dataclass
class Bundle:
    """Everything about one dataset, entity-indexed."""

    name: str
    pairs: pl.DataFrame
    drugs: pl.DataFrame
    targets: pl.DataFrame
    drug_idx: np.ndarray = field(repr=False, default=None)
    target_idx: np.ndarray = field(repr=False, default=None)
    y: np.ndarray = field(repr=False, default=None)
    is_censored: np.ndarray = field(repr=False, default=None)
    smiles: list[str] = field(repr=False, default=None)
    sequences: list[str] = field(repr=False, default=None)
    drug_ids: np.ndarray = field(repr=False, default=None)
    target_ids: np.ndarray = field(repr=False, default=None)
    drug_groups: np.ndarray = field(repr=False, default=None)
    target_groups: np.ndarray = field(repr=False, default=None)

    @property
    def n_pairs(self) -> int:
        return int(self.pairs.height)

    @property
    def n_drugs(self) -> int:
        return int(self.drugs.height)

    @property
    def n_targets(self) -> int:
        return int(self.targets.height)

    @property
    def cfg(self) -> dict:
        return CFG["datasets"][self.name]


def load_bundle(dataset: str, processed_dir: Path | None = None) -> Bundle:
    pdir = Path(processed_dir or repo_path("processed"))
    need = [pdir / f"{dataset}_{k}.parquet" for k in ("pairs", "drugs", "targets")]
    for p in need:
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing -- run data_prep.py first.")
    pairs = pl.read_parquet(need[0])
    drugs = pl.read_parquet(need[1]).sort("drug_idx")
    targets = pl.read_parquet(need[2]).sort("target_idx")

    # canonical SMILES, i.e. canonicalisation happens BEFORE any truncation
    smiles = drugs["smiles_canonical"].to_list()
    fallback = drugs["smiles_as_distributed"].to_list()
    smiles = [s if s else fallback[i] for i, s in enumerate(smiles)]

    return Bundle(
        name=dataset,
        pairs=pairs,
        drugs=drugs,
        targets=targets,
        drug_idx=pairs["drug_idx"].to_numpy().astype(np.int64),
        target_idx=pairs["target_idx"].to_numpy().astype(np.int64),
        y=pairs["y"].to_numpy().astype(np.float64),   # float64 on purpose, see header
        is_censored=pairs["is_censored"].to_numpy().astype(bool),
        smiles=smiles,
        sequences=targets["sequence"].to_list(),
        drug_ids=pairs["drug_id"].to_numpy(),
        target_ids=pairs["target_id"].to_numpy(),
        drug_groups=pairs["drug_group"].to_numpy(),
        target_groups=pairs["target_group"].to_numpy(),
    )


# ========================================================================= manifests
@dataclass
class Fold:
    dataset: str
    regime: str
    fold: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    manifest_path: str
    manifest_sha256: str
    info: dict

    def summary(self) -> dict:
        d = {
            "dataset": self.dataset,
            "regime": self.regime,
            "fold": self.fold,
            "n_train": int(self.train.size),
            "n_val": int(self.val.size),
            "n_test": int(self.test.size),
            "manifest": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
        }
        return d


def manifest_path(dataset: str, regime: str, splits_dir: Path | None = None) -> Path:
    sdir = Path(splits_dir or repo_path("splits"))
    k = int(CFG["splits"]["k_folds"])
    k_a5 = int(CFG["splits"]["a5_folds"])
    names = {
        "random": f"{dataset}_random_k{k}.json",
        "colddrug": f"{dataset}_colddrug_k{k}.json",
        "coldtarget": f"{dataset}_coldtarget_k{k}.json",
        # design 8.5.1 (revision 2)
        "a5-C1": f"{dataset}_a5-C1_k{k_a5}.json",
        "a5-C2": f"{dataset}_a5-C2_k{k_a5}.json",
        # design 8.5.4: superseded names kept only so that asking for them hits the
        # explicit SUPERSEDED_BY refusal instead of a confusing KeyError
        "a5-colddrug": f"{dataset}_ctrl-C1_k{k_a5}.json",
        "a5-coldtarget": f"{dataset}_ctrl-C2_k{k_a5}.json",
        "published6": f"{dataset}_published6.json",
    }
    if regime not in names:
        raise KeyError(f"unknown regime {regime!r}; known: {sorted(names)}")
    return sdir / names[regime]


def read_manifest(dataset: str, regime: str, splits_dir: Path | None = None) -> dict:
    """Parse a manifest and REFUSE any file marked superseded (design 8.5.4)."""
    p = manifest_path(dataset, regime, splits_dir)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} missing. The six main manifests come from `data_splits.py` and the "
            "four A5 manifests from `a5_control.py --build` (design 4.4 / 8.5.1)."
        )
    man = json.loads(p.read_text(encoding="utf-8"))
    if man.get("SUPERSEDED_BY"):
        raise SystemExit(
            f"ABORT: {p.name} is SUPERSEDED by {man['SUPERSEDED_BY']} and must not be "
            f"loaded by any run (design 8.5.4).\nreason: {man.get('SUPERSEDED_REASON')}"
        )
    return man


PROCESSED_FILES = [
    "{ds}_pairs.parquet", "{ds}_drugs.parquet", "{ds}_targets.parquet",
    "{ds}_drug_tanimoto_ecfp4.npy", "{ds}_target_identity_alnlen.npy",
    "{ds}_target_identity_minlen.npy",
]


def processed_checksum_path(processed_dir: Path | None = None) -> Path:
    return Path(processed_dir or repo_path("processed")) / "MANIFEST.sha256"


def write_processed_checksums(processed_dir: Path | None = None,
                              datasets=("davis", "kiba")) -> Path:
    """Pin the files the manifests index into (audit MAJOR-9).

    The split manifests are pure integer pair indices into
    `data/processed/{ds}_pairs.parquet`, and `Z2_nn_copy` reads the similarity
    matrices. The raw release is SHA-256-pinned in `data/verification.json`, but the
    pinning stopped one step short of what the runs actually read: if `data_prep.py`
    were re-run and the row order changed by one, every manifest would silently point
    at different pairs. This file closes that gap and is verified in every run.
    """
    pdir = Path(processed_dir or repo_path("processed"))
    lines = []
    for ds in datasets:
        for pat in PROCESSED_FILES:
            p = pdir / pat.format(ds=ds)
            if p.is_file():
                lines.append(f"{sha256_file(p)}  {p.name}")
    out = processed_checksum_path(pdir)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_processed_checksums(processed_dir: Path | None = None) -> dict:
    """Hard gate: the processed data must be byte-identical to what was pinned."""
    pdir = Path(processed_dir or repo_path("processed"))
    cs = processed_checksum_path(pdir)
    if not cs.is_file():
        raise SystemExit(
            f"ABORT: {cs} missing. Create it once with "
            "`python -c \"import data; data.write_processed_checksums()\"` so every run "
            "can prove it read the same processed data (audit MAJOR-9).")
    rows, bad, missing = [], [], []
    for line in cs.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split()[0], line.split()[-1]
        p = pdir / name
        if not p.is_file():
            missing.append(name)
            continue
        actual = sha256_file(p)
        rows.append({"file": name, "ok": actual.lower() == digest.lower(),
                     "sha256": actual})
        if not rows[-1]["ok"]:
            bad.append(name)
    rep = {"checksum_file": str(cs), "n_files_checked": len(rows),
           "mismatched": bad, "missing": missing,
           "digests": {r["file"]: r["sha256"] for r in rows},
           "all_ok": not bad and not missing}
    if not rep["all_ok"]:
        raise SystemExit("ABORT: processed-data checksum verification failed: "
                         f"mismatched={bad} missing={missing}")
    return rep


def verify_manifest_checksums(splits_dir: Path | None = None) -> dict:
    """Check every manifest against data/splits/MANIFEST.sha256 before anything runs.

    A silently changed split is the one failure mode that would invalidate every
    paired statistic without leaving a trace (design 4.4), so this is a hard gate
    rather than a warning.
    """
    sdir = Path(splits_dir or repo_path("splits"))
    cs = sdir / "MANIFEST.sha256"
    if not cs.is_file():
        raise SystemExit(f"ABORT: {cs} missing -- the split manifests cannot be "
                         "verified (design 4.4).")
    rows, mismatched, missing = [], [], []
    for line in cs.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        digest, name = parts[0], parts[-1].lstrip("*")
        p = sdir / Path(name).name
        if not p.is_file():
            missing.append(name)
            continue
        actual = sha256_file(p)
        ok = actual.lower() == digest.lower()
        rows.append({"file": p.name, "expected": digest, "actual": actual, "ok": ok})
        if not ok:
            mismatched.append(p.name)
    rep = {"checksum_file": str(cs), "n_files_checked": len(rows),
           "n_mismatched": len(mismatched), "n_missing": len(missing),
           "mismatched": mismatched, "missing": missing,
           "all_ok": not mismatched and not missing}
    if not rep["all_ok"]:
        raise SystemExit("ABORT: split manifest checksum verification failed: "
                         f"mismatched={mismatched} missing={missing}")
    return rep


def _group_lists(entry: dict, prefix: str) -> dict:
    return {k: v for k, v in entry.items()
            if k.startswith(prefix) and k.endswith("_groups")}


def load_fold(dataset: str, regime: str, fold: int,
              splits_dir: Path | None = None, arm: str | None = None) -> Fold:
    """Read one fold from the manifests produced by `data_splits.py`.

    The on-disk schema (read from the actual files, 2026-12-07):
        top level : dataset, regime ('random' | 'cold-drug' | 'cold-target' |
                    'A5-ctrl-C1' | 'A5-ctrl-C2'), n_folds, n_pairs_dataset, method,
                    seed, env, folds[]
        fold      : fold (ZERO-BASED), train_pairs, val_pairs, test_pairs,
                    train/val/test_drug_groups, train/val/test_target_groups,
                    achieved {n_*, frac_*}
        A5 fold   : fold, parent_cold_fold, parent_random_fold, eval_pairs, val_pairs,
                    matched_train_pair_count, arms{cold,warm,full}, matching{16 flags},
                    seeds, reconciliation                       (design 8.5.3, rev 2)
    For an A5 manifest `arm` is REQUIRED and selects the training condition; all arms
    share `eval_pairs` as the test set and `val_pairs` as the validation set, which is
    what makes the decomposition of design 8.2.2 exactly additive. An arm whose
    `source` is `reuse_main_grid` carries no `train_pairs` and must not be trained --
    it is a re-analysis of a saved main-grid `predictions.parquet`.
    """
    p = manifest_path(dataset, regime, splits_dir)
    man = read_manifest(dataset, regime, splits_dir)
    entry = next((f for f in man["folds"] if int(f["fold"]) == int(fold)), None)
    if entry is None:
        raise KeyError(f"fold {fold} not in {p.name} (has "
                       f"{[f['fold'] for f in man['folds']]}; folds are ZERO-BASED)")

    if "arms" in entry:                       # an A5 manifest (design 8.5.3)
        if arm is None:
            raise ValueError(f"{p.name} is an A5 manifest: `arm` is required "
                             f"(one of {sorted(entry['arms'])})")
        if not entry["matching"]["ALL_CHECKS_PASS"]:
            raise SystemExit(
                f"ABORT: {p.name} fold {fold} has ALL_CHECKS_PASS=false; design 8.5.3 "
                "forbids any run on such a manifest.")
        armd = entry["arms"][arm]
        if armd["source"] != "train" or armd["train_pairs"] is None:
            raise SystemExit(
                f"ABORT: arm {arm!r} of {p.name} fold {fold} has source="
                f"{armd['source']!r}: it is a re-analysis of {armd['main_grid_selector']}"
                " and must not be retrained (design 8.2.1).")
        info = {k: v for k, v in entry.items() if k not in ("eval_pairs", "val_pairs")}
        info["arm"] = arm
        info["manifest_regime"] = man.get("regime")
        info["control"] = man.get("control")
        info["grouping"] = man.get("grouping")
        info["a5_config"] = man.get("config")
        info["arms"] = {k: {kk: vv for kk, vv in v.items() if kk != "train_pairs"}
                        for k, v in entry["arms"].items()}
        return Fold(
            dataset=dataset, regime=regime, fold=int(fold),
            train=np.asarray(armd["train_pairs"], dtype=np.int64),
            val=np.asarray(entry["val_pairs"], dtype=np.int64),
            test=np.asarray(entry["eval_pairs"], dtype=np.int64),
            manifest_path=str(p), manifest_sha256=sha256_file(p), info=info,
        )

    info = {k: v for k, v in entry.items() if not k.endswith("_pairs")}
    info["manifest_regime"] = man.get("regime")
    info["manifest_method"] = man.get("method")
    info["manifest_seed"] = man.get("seed")
    return Fold(
        dataset=dataset,
        regime=regime,
        fold=int(fold),
        train=np.asarray(entry["train_pairs"], dtype=np.int64),
        val=np.asarray(entry["val_pairs"], dtype=np.int64),
        test=np.asarray(entry["test_pairs"], dtype=np.int64),
        manifest_path=str(p),
        manifest_sha256=sha256_file(p),
        info=info,
    )


def manifest_sha256(dataset: str, regime: str,
                    splits_dir: Path | None = None) -> str | None:
    """SHA-256 of the manifest a cell would load (re-audit RM-1 resume key)."""
    try:
        return sha256_file(manifest_path(dataset, regime, splits_dir))
    except (FileNotFoundError, OSError, KeyError):
        return None


def fold_ids(dataset: str, regime: str, splits_dir: Path | None = None) -> list[int]:
    """The fold identifiers actually present in the manifest (zero-based)."""
    return [int(f["fold"]) for f in read_manifest(dataset, regime, splits_dir)["folds"]]


def n_folds_in(dataset: str, regime: str, splits_dir: Path | None = None) -> int:
    return len(fold_ids(dataset, regime, splits_dir))


def assert_fold_is_leak_free(bundle: Bundle, fold: Fold) -> dict:
    """design 4.1: re-run the entity-disjointness assertions at TRAIN TIME.

    The manifest was audited when it was built; this re-checks it against the data
    actually loaded, so a manifest/dataset mismatch cannot pass silently.
    """
    res = {"regime": fold.regime, "checks": {}}
    s_tr, s_va, s_te = (set(a.tolist()) for a in (fold.train, fold.val, fold.test))
    res["checks"]["pairs_train_test_disjoint"] = not (s_tr & s_te)
    res["checks"]["pairs_train_val_disjoint"] = not (s_tr & s_va)
    res["checks"]["pairs_val_test_disjoint"] = not (s_va & s_te)

    if fold.regime in ("a5-C1", "a5-C2"):
        # design 8.2.1 property 1 and 8.2.3: the evaluated pairs were never trained on
        # by any arm; the WARM arm must contain all evaluated ENTITIES and the COLD arm
        # none of them.
        g = (bundle.drug_groups if fold.regime == "a5-C1" else bundle.target_groups)
        g_tr, g_va, g_te = (set(g[a].tolist()) for a in (fold.train, fold.val, fold.test))
        arm = fold.info.get("arm")
        res["checks"]["a5_eval_pairs_not_in_train"] = not (
            set(fold.test.tolist()) & set(fold.train.tolist()))
        res["checks"]["a5_eval_pairs_not_in_val"] = not (
            set(fold.test.tolist()) & set(fold.val.tolist()))
        res["checks"]["a5_val_entities_not_in_train"] = not (g_va & g_tr)
        if arm == "warm":
            res["checks"]["a5_warm_contains_all_evaluated_entities"] = g_te <= g_tr
        elif arm == "cold":
            res["checks"]["a5_cold_contains_no_evaluated_entity"] = not (g_te & g_tr)
        res["arm"] = arm
    elif fold.regime in ("colddrug", "coldtarget"):
        g = bundle.drug_groups if fold.regime == "colddrug" else bundle.target_groups
        g_tr, g_va, g_te = (set(g[a].tolist()) for a in (fold.train, fold.val, fold.test))
        res["checks"]["cold_test_entities_not_in_train_or_val"] = not (g_te & (g_tr | g_va))
        res["checks"]["cold_val_entities_not_in_train"] = not (g_va & g_tr)
    failed = [k for k, v in res["checks"].items() if not v]
    res["all_passed"] = not failed
    res["failed"] = failed
    if failed:
        raise SystemExit(f"ABORT: leakage assertion failed at train time: {failed}")
    return res


# ========================================================================= vocabulary
class CharVocab:
    """Character vocabulary. BUILT FROM TRAINING ENTITIES ONLY (design 5.1)."""

    def __init__(self, chars: list[str]):
        self.itos = ["<pad>", "<unk>"] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_strings(cls, strings: list[str]) -> "CharVocab":
        return cls(sorted({c for s in strings for c in s}))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str, max_len: int) -> np.ndarray:
        out = np.full(max_len, PAD, dtype=np.int64)
        for i, c in enumerate(s[:max_len]):
            out[i] = self.stoi.get(c, UNK)
        return out

    def encode_many(self, strings: list[str], max_len: int) -> np.ndarray:
        return np.stack([self.encode(s, max_len) for s in strings])

    def coverage(self, strings: list[str]) -> dict:
        tot = unk = 0
        for s in strings:
            for c in s:
                tot += 1
                unk += int(c not in self.stoi)
        return {"n_chars": tot, "n_unk": unk,
                "unk_pct": round(100.0 * unk / tot, 4) if tot else 0.0}

    def to_dict(self) -> dict:
        return {"size": len(self), "itos": self.itos}


def build_train_vocabs(bundle: Bundle, train_pairs: np.ndarray) -> dict:
    """SMILES + amino-acid vocabularies from the training fold only (design 5.1)."""
    tr_drugs = np.unique(bundle.drug_idx[train_pairs])
    tr_targets = np.unique(bundle.target_idx[train_pairs])
    smi_v = CharVocab.from_strings([bundle.smiles[i] for i in tr_drugs])
    prot_v = CharVocab.from_strings([bundle.sequences[i] for i in tr_targets])
    report = {
        "n_train_drugs": int(tr_drugs.size),
        "n_train_targets": int(tr_targets.size),
        "smiles_vocab_size": len(smi_v),
        "protein_vocab_size": len(prot_v),
        "smiles_vocab": smi_v.itos,
        "protein_vocab": prot_v.itos,
        # how much of the full dataset falls outside the training alphabet
        "smiles_unk_full_dataset": smi_v.coverage(bundle.smiles),
        "protein_unk_full_dataset": prot_v.coverage(bundle.sequences),
    }
    return {"smiles": smi_v, "protein": prot_v, "report": report}


# ========================================================================== features
def _cache_dir() -> Path:
    d = repo_path("cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def ecfp_matrix(bundle: Bundle, use_cache: bool = True) -> np.ndarray:
    """ECFP4 (Morgan r=2, 2048 bits) per DRUG, uint8. Entity-deterministic: no leak."""
    r = int(CFG["features"]["ecfp"]["radius"])
    nb = int(CFG["features"]["ecfp"]["n_bits"])
    cache = _cache_dir() / f"ecfp_{bundle.name}_r{r}_{nb}.npy"
    if use_cache and cache.is_file():
        m = np.load(cache)
        if m.shape == (bundle.n_drugs, nb):
            return m
    if use_cache:                      # parallel runs share this file
        with utils.file_lock(cache):
            if cache.is_file():
                m = np.load(cache)
                if m.shape == (bundle.n_drugs, nb):
                    return m
            return _build_ecfp(bundle, r, nb, cache)
    return _build_ecfp(bundle, r, nb, None)


def _build_ecfp(bundle: Bundle, r: int, nb: int, cache: Path | None) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=nb)
    out = np.zeros((bundle.n_drugs, nb), dtype=np.uint8)
    for i, smi in enumerate(bundle.smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"{bundle.name}: drug {i} SMILES unparsable: {smi!r}")
        fp = gen.GetFingerprintAsNumPy(mol)
        out[i] = fp.astype(np.uint8)
    if cache is not None:
        np.save(cache, out)
    return out


def aac_matrix(bundle: Bundle, use_cache: bool = True) -> np.ndarray:
    """20-dim amino-acid composition per TARGET, float32 (fractions, sum = 1)."""
    cache = _cache_dir() / f"aac_{bundle.name}.npy"
    if use_cache and cache.is_file():
        m = np.load(cache)
        if m.shape == (bundle.n_targets, len(AA_ORDER)):
            return m
    lock = utils.file_lock(cache) if use_cache else _nullcontext()
    with lock:
        if use_cache and cache.is_file():
            m = np.load(cache)
            if m.shape == (bundle.n_targets, len(AA_ORDER)):
                return m
        return _build_aac(bundle, cache if use_cache else None)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _build_aac(bundle: Bundle, cache: Path | None) -> np.ndarray:
    out = np.zeros((bundle.n_targets, len(AA_ORDER)), dtype=np.float32)
    idx = {c: j for j, c in enumerate(AA_ORDER)}
    for i, seq in enumerate(bundle.sequences):
        counts = np.zeros(len(AA_ORDER), dtype=np.float64)
        for ch in seq:
            j = idx.get(ch)
            if j is not None:
                counts[j] += 1.0        # non-standard residues (e.g. 'X') are ignored
        s = counts.sum()
        out[i] = (counts / s if s > 0 else counts).astype(np.float32)
    if cache is not None:
        np.save(cache, out)
    return out


def group_positions(bundle: Bundle, side: str) -> dict[str, int]:
    """Row/column index of each entity GROUP in the precomputed similarity matrices.

    `data_leakage.py` (dataset-curator) built them over the deduplicated groups with
    `.unique(subset=[..._group], keep="first").sort(..._group)`, i.e. rows are the
    SORTED UNIQUE group ids. Reproduced here so the matrices can be reused instead of
    recomputed (Davis: 68 drug / 379 target groups; KIBA: 2068 / 229).
    """
    col = {"drug": "drug_group", "target": "target_group"}[side]
    table = bundle.drugs if side == "drug" else bundle.targets
    groups = sorted(set(table[col].to_list()))
    return {g: i for i, g in enumerate(groups)}


def drug_group_tanimoto(bundle: Bundle, processed_dir: Path | None = None) -> np.ndarray:
    """ECFP4 Tanimoto between drug GROUPS, from data/processed (never recomputed)."""
    pdir = Path(processed_dir or repo_path("processed"))
    p = pdir / f"{bundle.name}_drug_tanimoto_ecfp4.npy"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing -- produced by data_leakage.py")
    m = np.load(p)
    n = len(group_positions(bundle, "drug"))
    if m.shape != (n, n):
        raise ValueError(f"{p.name} is {m.shape}, expected ({n}, {n})")
    return m


def target_group_identity(bundle: Bundle, convention: str = "alnlen",
                          processed_dir: Path | None = None) -> np.ndarray:
    """Global-alignment identity between target GROUPS, as a FRACTION in [0, 1].

    The cached matrices are in percent; `convention` selects the denominator
    ('alnlen' = n_identical / alignment length, the EMBOSS Needle convention used for
    the reported statistics; 'minlen' = n_identical / min(len_a, len_b)).
    """
    pdir = Path(processed_dir or repo_path("processed"))
    p = pdir / f"{bundle.name}_target_identity_{convention}.npy"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing -- produced by data_leakage.py")
    m = np.load(p)
    n = len(group_positions(bundle, "target"))
    if m.shape != (n, n):
        raise ValueError(f"{p.name} is {m.shape}, expected ({n}, {n})")
    return (m / 100.0).astype(np.float32)


class TrainOnlyScaler:
    """Standardises a feature block using statistics from TRAINING ROWS ONLY (5.1)."""

    def __init__(self):
        self.mu = None
        self.sigma = None

    def fit(self, X: np.ndarray) -> "TrainOnlyScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0, ddof=0)
        sd[sd < 1e-12] = 1.0
        self.sigma = sd
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mu is None:
            raise RuntimeError("scaler not fitted")
        return ((np.asarray(X, dtype=np.float64) - self.mu) / self.sigma).astype(np.float32)

    def to_dict(self) -> dict:
        return {"fitted": self.mu is not None,
                "n_features": None if self.mu is None else int(self.mu.size),
                "mu_first5": None if self.mu is None else self.mu[:5].tolist(),
                "sigma_first5": None if self.sigma is None else self.sigma[:5].tolist()}


def fit_aac_scaler(bundle: Bundle, aac: np.ndarray, train_pairs: np.ndarray) -> TrainOnlyScaler:
    """mu/sigma from the AAC of the TRAINING ROWS (pair-weighted, design 5.1)."""
    rows = aac[bundle.target_idx[train_pairs]]
    return TrainOnlyScaler().fit(rows)


# ------------------------------------------------------------------- molecular graphs
_ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As",
    "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti",
    "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt",
    "Hg", "Pb", "Unknown",
]
GRAPH_NODE_DIM = len(_ATOM_SYMBOLS) + 11 + 11 + 11 + 1   # = 78, as in GraphDTA


def _one_of_k(x, allowable, allow_last_fallback=True):
    if x not in allowable:
        if not allow_last_fallback:
            raise ValueError(f"{x} not in {allowable}")
        x = allowable[-1]
    return [float(x == s) for s in allowable]


def _atom_features(atom) -> list[float]:
    """78-dim atom feature vector following Nguyen et al. 2020 (GraphDTA)."""
    return (
        _one_of_k(atom.GetSymbol(), _ATOM_SYMBOLS)
        + _one_of_k(atom.GetDegree(), list(range(11)))
        + _one_of_k(atom.GetTotalNumHs(), list(range(11)))
        + _one_of_k(atom.GetImplicitValence(), list(range(11)))
        + [float(atom.GetIsAromatic())]
    )


def build_graph_cache(bundle: Bundle, use_cache: bool = True, log=None) -> list:
    """design 9.3-4: HARD REQUIREMENT. One PyG `Data` per drug, cached on disk.

    Edges are undirected (both directions stored) with a self-loop on every atom, so
    GINConv always sees a non-empty neighbourhood (single-atom molecules included).
    """
    import torch
    from torch_geometric.data import Data

    cache = _cache_dir() / f"graphs_{bundle.name}_v1.pt"

    def _load():
        obj = torch.load(cache, weights_only=False)
        if obj.get("n_drugs") == bundle.n_drugs and obj.get("node_dim") == GRAPH_NODE_DIM:
            return obj["graphs"]
        return None

    if use_cache and cache.is_file():
        got = _load()
        if got is not None:
            return got
    if use_cache:
        # HARD requirement of design 9.3-4 and a shared file: parallel runs must not
        # both write it (`run_all --parallel` also prebuilds it before fanning out).
        with utils.file_lock(cache):
            if cache.is_file():
                got = _load()
                if got is not None:
                    return got
            return _build_graphs(bundle, cache, log)
    return _build_graphs(bundle, None, log)


def _build_graphs(bundle: Bundle, cache: Path | None, log=None) -> list:
    import torch
    from torch_geometric.data import Data

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    graphs = []
    for i, smi in enumerate(bundle.smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"{bundle.name}: drug {i} SMILES unparsable: {smi!r}")
        x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
        src, dst = [], []
        for b in mol.GetBonds():
            a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            src += [a, c]
            dst += [c, a]
        for a in range(mol.GetNumAtoms()):      # self-loops
            src.append(a)
            dst.append(a)
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        graphs.append(Data(x=x, edge_index=edge_index))
    if cache is not None:
        torch.save({"graphs": graphs, "n_drugs": bundle.n_drugs,
                    "node_dim": GRAPH_NODE_DIM, "dataset": bundle.name}, cache)
        if log:
            log.info("graph cache written: %s (%d molecules)", cache, len(graphs))
    return graphs


# ========================================================================== batching
def iterate_batches(idx: np.ndarray, batch_size: int, shuffle: bool,
                    rng: np.random.Generator | None = None):
    """Index batcher. No torch DataLoader: entity tensors live on the GPU and are
    gathered per batch, which avoids Windows worker spawn entirely (profile note)."""
    order = idx if not shuffle else (rng or np.random.default_rng(0)).permutation(idx)
    for s in range(0, order.size, batch_size):
        yield order[s:s + batch_size]


@dataclass
class EncodedData:
    """Entity-indexed tensors/arrays shared by every setting of one fold."""

    bundle: Bundle
    vocabs: dict
    drug_tokens: np.ndarray            # (n_drugs, smiles_max_len) int64
    prot_tokens: np.ndarray            # (n_targets, protein_max_len) int64
    ecfp: np.ndarray                   # (n_drugs, 2048) uint8
    aac_raw: np.ndarray                # (n_targets, 20) float32
    aac_scaled: np.ndarray             # (n_targets, 20) float32, train-fitted scaler
    scaler: TrainOnlyScaler
    graphs: list | None = None
    provenance: dict = field(default_factory=dict)


def truncation_stats(bundle: Bundle) -> dict:
    """The measured cost of the design 3(c) truncation lengths, logged per run.

    These exact numbers go into the paper's limitations section, so they are computed
    from the data rather than quoted: Davis @1200 -> 13.80 % of targets truncated
    (61/442, mean 260.6 residues lost); KIBA @1000 -> 19.21 % (44/229, mean 377.3).
    """
    ds = bundle.cfg
    pmax = int(ds["protein_max_len"])
    smax = int(ds["smiles_max_len"])
    slen = np.array([len(s) for s in bundle.sequences])
    dlen = np.array([len(s) for s in bundle.smiles])
    dlen_raw = np.array([len(s) for s in
                         bundle.drugs["smiles_as_distributed"].to_list()])
    cut_t = slen > pmax
    cut_d = dlen > smax
    return {
        "protein_max_len": pmax,
        "n_targets": int(slen.size),
        "n_targets_truncated": int(cut_t.sum()),
        "pct_targets_truncated": round(100.0 * float(cut_t.mean()), 3),
        "mean_residues_lost_per_truncated_target": (
            round(float(np.mean(slen[cut_t] - pmax)), 2) if cut_t.any() else 0.0),
        "smiles_max_len": smax,
        "n_drugs": int(dlen.size),
        "n_drugs_truncated_canonical": int(cut_d.sum()),
        "pct_drugs_truncated_canonical": round(100.0 * float(cut_d.mean()), 3),
        "pct_drugs_truncated_if_as_distributed": round(
            100.0 * float((dlen_raw > smax).mean()), 3),
        "note": "SMILES are canonicalised BEFORE truncation; the last field shows what "
                "truncating the distributed strings would have cost instead",
    }


def prepare_fold_features(
    bundle: Bundle, fold: Fold, need_graphs: bool = False, log=None
) -> EncodedData:
    """Step 4 + 5 of design 5.1, in that order, for one fold.

    Everything data-dependent (the character vocabularies, the AAC scaler) is fitted
    on `fold.train` only; everything entity-deterministic is cached globally.
    """
    ds = bundle.cfg
    vocabs = build_train_vocabs(bundle, fold.train)
    drug_tokens = vocabs["smiles"].encode_many(bundle.smiles, int(ds["smiles_max_len"]))
    prot_tokens = vocabs["protein"].encode_many(bundle.sequences, int(ds["protein_max_len"]))
    ecfp = ecfp_matrix(bundle)
    aac = aac_matrix(bundle)
    scaler = fit_aac_scaler(bundle, aac, fold.train)
    graphs = build_graph_cache(bundle, log=log) if need_graphs else None
    return EncodedData(
        bundle=bundle,
        vocabs=vocabs,
        drug_tokens=drug_tokens,
        prot_tokens=prot_tokens,
        ecfp=ecfp,
        aac_raw=aac,
        aac_scaled=scaler.transform(aac),
        scaler=scaler,
        graphs=graphs,
        provenance={
            "vocab_report": vocabs["report"],
            "aac_scaler": scaler.to_dict(),
            "smiles_max_len": int(ds["smiles_max_len"]),
            "protein_max_len": int(ds["protein_max_len"]),
            "truncation": truncation_stats(bundle),
            "ecfp": dict(CFG["features"]["ecfp"]),
            "graph_node_dim": GRAPH_NODE_DIM if need_graphs else None,
            "fitted_on": {"n_train_pairs": int(fold.train.size)},
        },
    )


def pair_feature_matrix(enc: EncodedData, pair_idx: np.ndarray, view: str) -> np.ndarray:
    """Dense per-pair matrix for the tree baselines (design 3: C1a / C1b).

    view = 'ecfp'      -> ECFP4 only                       (C1a, exactly as scoped)
    view = 'ecfp_aac'  -> ECFP4 || AAC (raw fractions)     (C1b, information-matched)
    view = 'aac'       -> AAC only
    Trees are scale-invariant, so the RAW AAC is used (no scaler) -- the scaler exists
    for the neural settings.
    """
    b = enc.bundle
    d = b.drug_idx[pair_idx]
    t = b.target_idx[pair_idx]
    if view == "ecfp":
        return enc.ecfp[d]
    if view == "aac":
        return enc.aac_raw[t]
    if view == "ecfp_aac":
        return np.hstack([enc.ecfp[d].astype(np.float32), enc.aac_raw[t]])
    raise KeyError(view)
