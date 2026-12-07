# Data card — Davis and KIBA (DeepDTA release)

- **Project:** `dti-deep-learning` · **Author:** `dataset-curator` · **Date:** 2026-12-05
- **Every number in this card was produced by a run**, not quoted from memory:
  `src/data_prep.py` → `data/verification.json`; `src/data_splits.py` →
  `data/splits_audit.json` + `data/splits/*.audit.json`;
  `src/leakage_descriptive.py` → `results/leakage_descriptive.csv`;
  `src/eda.py` → `results/eda_stats.json` + `results/figures/`.
  Anything that could not be computed says **`not computed`** and gives the reason.

---

## 1. Source and retrieval

| | Davis | KIBA |
|---|---|---|
| Release | DeepDTA, `https://github.com/hkmztrk/DeepDTA`, branch `master`, directory `data/davis/` | same, `data/kiba/` |
| Retrieved | 2026-12-05, HTTPS from `raw.githubusercontent.com` | same |
| Stored at | `D:\ResearchSystem\datasets\davis\deepdta\` | `D:\ResearchSystem\datasets\kiba\deepdta\` |
| Reached from project | `experiment\data\raw\davis` (NTFS junction) | `experiment\data\raw\kiba` (NTFS junction) |
| Bytes downloaded | 1,000,518 | 8,076,020 |
| **Total** | **9,076,538 bytes = 8.66 MB** (< the 50 MB expected in `design.md` § 2.1; no 500 MB warning needed) | |

### SHA-256 of every raw file

Davis (`D:\ResearchSystem\datasets\davis\MANIFEST.sha256`):

```
d9e9dc9091e5915e520b394eb1950726c8073421ac8d443b6382fcc4534283a3  deepdta\DeepDTA-data-README.md
c2045f98063a2974d51b875ccc4563f2e7b9c938d161ba2a72692c7e923fdcc1  deepdta\drug-drug_similarities_2D.txt
e2c3d003d49aff61f70be24feafd8d084b0df9404d919338088855828e252d88  deepdta\drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt
141094d99510a52091d2ea1b05be7c1f66b2c5fcaeeeb261eaf4cbf2128bde6d  deepdta\ligands_can.txt
58b3cd168ed12962eb856e4e4e5dab1abbd42d6c0912eed2b9987bf578c7fafd  deepdta\ligands_iso.txt
187cedeee10cd3b58af915a2861a5ed0c4ff42a2d728f4dea5e0b47e3d75b291  deepdta\proteins.txt
9855c4f234ec6dd18295b0e0cd6ee54214cafa908c6eb1d447b47d454fc0294a  deepdta\Y
c97589fa2fae318b01870854af0ab6fdd155dd38524cc6ac1d0319418ac6d568  deepdta\folds\test_fold_setting1.txt
bb7a63b2178c40a4e2417bc701b95511407787fa5eabb6a43a695fe6bd722f56  deepdta\folds\train_fold_setting1.txt
```

KIBA (`D:\ResearchSystem\datasets\kiba\MANIFEST.sha256`):

```
d9e9dc9091e5915e520b394eb1950726c8073421ac8d443b6382fcc4534283a3  deepdta\DeepDTA-data-README.md
0b062d3f51e80b63acda95bcc6364cacafa744d1dcd2d97293ccc878540b5732  deepdta\kiba_binding_affinity_v2.txt
a95797abaf31b17bd2471dbf3e3476f588d5a79797903cc156528f66e55c963b  deepdta\ligands_can.txt
b141f83ca38af4bf53c6bb70cd466e8bdf4fd175d52102ebc41f15a986df9012  deepdta\ligands_iso.txt
2ba9dbc2959d88b0740aaf28828c4c611c2dbd1c2019547eb2ec1c3daa192604  deepdta\proteins.txt
53857b84218ba3d60293c70ab79e2abd83d615d06218c73c150f6dfb4c7134a6  deepdta\Y
92801eec2caddf950235c6c6a46d999d2eeeaa6d35cbeffd68c72a5cf54b208d  deepdta\folds\test_fold_setting1.txt
da74eeeb2c3e7d52a2fd6daac0dc105bba097c222337230eec69d9fd7e1c301e  deepdta\folds\train_fold_setting1.txt
```

**Not downloaded on purpose:** `kiba/kiba_drug_sim.txt` (26.2 MB) and
`davis/target-target_similarities_WS.txt` (0.98 MB) — pre-computed similarity
matrices used only by KronRLS/SimBoost, which are not settings in `design.md`.
We compute ECFP4 Tanimoto and Needleman–Wunsch identity ourselves.

---

## 2. Licence and redistribution (V4) — read this before publishing anything

| Item | Finding | Consequence |
|---|---|---|
| **DeepDTA GitHub repository** | **No `LICENSE` file exists in the repository tree** (checked via the GitHub trees API, 2026-12-05: 41 blobs, none named `LICENSE`/`COPYING`). Redistribution terms are therefore **unspecified**. | **Do not bundle these files with the manuscript or in a public repository.** Cite and link to `https://github.com/hkmztrk/DeepDTA` instead. Our released artefacts contain **pair indices and entity IDs only**, never the affinity values or sequences. |
| **DeepDTA article** (`10.1093/bioinformatics/bty593`) | "© The Author(s) 2018. Published by Oxford University Press"; the article page carries an open-access tag of **CC BY-NC**. | The *paper* may be quoted/cited normally; the CC BY-NC tag covers the article, not necessarily the GitHub data files. |
| **Davis et al. 2011** (`10.1038/nbt.1990`) | Nature Biotechnology, © Springer Nature. Underlying Kd table distributed as supplementary data; an independent copy is hosted at `http://staff.cs.utu.fi/~aatapa/data/DrugTarget/` (linked by the DeepDTA data README). | Must be cited for any Davis experiment. Do not redistribute the supplementary table. |
| **Tang et al. 2014** (`10.1021/ci400709d`) | J Chem Inf Model, © American Chemical Society. | Must be cited for any KIBA experiment. |
| **He et al. 2017, SimBoost** (`10.1186/s13321-017-0209-z`) | *Journal of Cheminformatics* — **open access, CC BY**. Source of the KIBA-score transformation DeepDTA adopted. | Cite when describing the KIBA transformation. |

**Summary for the paper's Data Availability statement:** *"Davis and KIBA were
obtained in the preprocessed form distributed with DeepDTA
(https://github.com/hkmztrk/DeepDTA). The original data are due to Davis et al.
(2011) and Tang et al. (2014); the KIBA score transformation follows He et al.
(2017). We redistribute no affinity values, SMILES or sequences; the split
manifests we release contain only pair indices and entity identifiers."*

**Open issue for the researcher:** the absence of a licence file means we cannot
state that redistribution is permitted. If a journal demands a deposited dataset,
the options are (a) deposit only indices (current plan), or (b) ask the DeepDTA
authors for written permission. **Not resolved by this agent.**

---

## 3. Citations (all DOIs verified live via the CrossRef API, 2026-12-05)

| Ref | Verified metadata |
|---|---|
| Davis M.I., Hunt J.P., Herrgard S. et al. (2011) *Comprehensive analysis of kinase inhibitor selectivity.* **Nature Biotechnology** 29:1046–1051. | `10.1038/nbt.1990` ✔ |
| Tang J., Szwajda A., Shakyawar S. et al. (2014) *Making Sense of Large-Scale Kinase Inhibitor Bioactivity Data Sets: A Comparative and Integrative Analysis.* **J. Chem. Inf. Model.** 54:735–743. | `10.1021/ci400709d` ✔ |
| Öztürk H., Özgür A., Ozkirimli E. (2018) *DeepDTA: deep drug–target binding affinity prediction.* **Bioinformatics** 34:i821–i829. | `10.1093/bioinformatics/bty593` ✔ |
| He T., Heidemeyer M., Ban F. et al. (2017) *SimBoost: a read-across approach for predicting drug–target binding affinities using gradient boosting machines.* **J. Cheminform.** 9. | `10.1186/s13321-017-0209-z` ✔ |
| Nguyen T., Le H., Quinn T.P. et al. *GraphDTA: predicting drug–target binding affinity with graph neural networks.* **Bioinformatics** 37:1140–1147. | `10.1093/bioinformatics/btaa921` ✔ — **note: CrossRef gives the print year as 2021, not 2020.** `design.md` cites it as "Nguyen et al. 2020" (advance-access year). Use 2021 in the reference list. |

---

## 4. Verification items V1–V5 (`design.md` § 2.4)

### V1 — entity and pair counts

| Quantity | Davis expected | Davis **actual** | KIBA expected | KIBA **actual** |
|---|---|---|---|---|
| Pairs | 30,056 | **30,056** ✔ | 118,254 | **118,254** ✔ |
| Drugs | 68 | **68** ✔ | 2,111 | **2,111** ✔ |
| Targets | 442 | **442** ✔ | 229 | **229** ✔ |
| Matrix shape | 68 × 442 | **68 × 442** | 2,111 × 229 | **2,111 × 229** |
| Possible cells | 30,056 | **30,056** | 483,419 | **483,419** |
| Observed / possible | 100 % | **100.000 %** — matrix is complete ✔ | 24.5 % | **24.462 %** |
| Unobserved (`nan`) cells | 0 | **0** | 365,165 | **365,165** |

**68 × 442 = 30,056 confirmed arithmetically and by the file: Davis is fully dense.**
No drug and no target has zero pairs in either dataset.

The published fold files also check out, which matters for the R6 calibration run:

| | Davis | KIBA |
|---|---|---|
| `folds/test_fold_setting1.txt` | 5,010 indices | 19,709 indices |
| `folds/train_fold_setting1.txt` | 5 folds of 5,010 / 5,009 / 5,009 / 5,009 / 5,009 | 5 folds of 19,709 each |
| Union | 30,056, all unique, exactly `range(0, 30056)` ✔ | 118,254, all unique, exactly `range(0, 118254)` ✔ |

So the published protocol is **one fixed held-out test set + 5 CV folds over the
rest** — a 6-way partition, matching the "6 subsets" description quoted in
`design.md` § 2.2. `design.md` calls it "the published 6-fold split"; the correct
description for the Methods section is the one above.

### V2 — the Davis censored mass

| | Expected | **Actual** |
|---|---|---|
| Davis pairs with pKd = 5 | 20,931 | **20,931** ✔ (69.64 % of pairs) |
| Davis pairs with raw Kd = 10,000 nM | — | **20,931** (identical set, as it must be) |

**V2 passes exactly** — this is the standard release, not a variant.
Davis Kd range: 0.016 – 10,000 nM → pKd range **5.000 – 10.7959**.

### V3 — the KIBA transformation, in DeepDTA's own words

Quoted from Öztürk, Özgür & Ozkirimli (2018), *Bioinformatics* 34:i821–i829,
retrieved from the publisher's article page on 2026-12-05 (not from a third party):

> "KIBA scores were constructed to optimize the consistency between Ki, Kd and IC50"

> "The KIBA dataset originally comprised 467 targets and 52 498 drugs."

The paper then describes the three-step transformation it adopts from He et al.
(2017):

> 1. "for each KIBA score, its negative was taken"
> 2. "the minimum value among the negatives was chosen"
> 3. "the absolute value of the minimum was added to all negative scores"

and the filtering:

> "filtered it to contain only drugs and targets with at least 10 interactions",
> "yielding a total of 229 unique proteins and 2111 unique drugs."

Table 1 of that paper lists **KIBA: 229 proteins, 2,111 compounds, 118,254
interactions** and **Davis (Kd): 442 proteins, 68 compounds, 30,056 interactions** —
both matching our files exactly. The Davis transform is given as
`pKd = −log10(Kd / 1e9)` (the article's HTML text extraction drops the division
bar; the same formula appears verbatim in the repository's `data/README.md`:
"For davis dataset, standard value is Kd in nM. In the article, we used the
transformation below: pK_d = -log_{10} \frac{K_d}{1e9}").

**We do not re-derive the KIBA score.** The file we parse,
`kiba_binding_affinity_v2.txt`, is the already-transformed ("v2") matrix; the
repository README states "Two versions of the binding affinity value txt files
correspond the original values and transformed values … In the article we used the
tranformed form." The values we read run **0.0 – 17.2002**, consistent with a
shifted-positive score. **V3 answered.**

Thresholds recorded for a possible later binarisation (not used here): Davis pKd 7
→ 2,502 positive pairs (8.32 %); KIBA 12.1 → 24,828 positive pairs (21.00 %).

### V4 — licence

See § 2 above. **Short answer: the data release carries no licence; the article is
CC BY-NC; do not redistribute the data files.**

### V5 — length distributions (drive the truncation decision)

Protein length (residues), over target IDs:

| | n | min | p25 | median | mean | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| Davis | 442 | 244 | 488.8 | 707 | 788.9 | 1015 | 1253.0 | 1389.6 | 2024.9 | 2549 |
| KIBA | 229 | 215 | 451 | 620 | 729.0 | 890 | 1200.4 | 1365.4 | 2476.6 | 4128 |

Canonical SMILES length (characters), over drug IDs:

| | n | min | p25 | median | mean | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| Davis | 68 | 32 | 45 | 53 | 54.2 | 61.3 | 69.3 | 71.7 | 79.0 | 81 |
| KIBA | 2,111 | 14 | 39 | 46 | 49.8 | 56 | 67 | 78 | 133.9 | 532 |

**Consequence for the truncation lengths fixed in `design.md` § 3(c):**

| | design truncation | % of entities truncated | mean residues/chars lost per truncated entity |
|---|---|---|---|
| Davis protein = 1200 | 1200 | **13.80 %** (61 of 442) | 260.6 residues |
| KIBA protein = 1000 | 1000 | **19.21 %** (44 of 229) | 377.3 residues |
| Davis SMILES = 85 | 85 | **0.00 %** of canonical SMILES (4.41 % of the *as-distributed* SMILES, which are longer) | — |
| KIBA SMILES = 100 | 100 | **2.08 %** of canonical SMILES (2.70 % as distributed) | — |

Two things `ml-engineer` must act on:
1. **Canonicalise before truncating.** RDKit canonical SMILES are shorter than the
   as-distributed strings; truncating the raw strings at 85 would clip 3 Davis
   drugs for no reason. Using canonical SMILES, Davis loses nothing at 85.
2. The protein truncation is **not** harmless (14–19 % of targets lose 250–380
   residues). `design.md` § 3(c) justifies this on DeepGS's sensitivity analysis and
   on the budget, and the decision stands — but it belongs in Limitations with
   these measured percentages, not as an unremarked default.

**Amino-acid alphabet:** KIBA uses only the 20 standard residues. **Davis contains
2 occurrences of the non-standard code `X`, in 1 target sequence.** The character
vocabulary built on the training fold (`design.md` § 5.1) must therefore have an
`<unk>` slot — and on Davis the `X` can land outside the training fold.

---

## 5. Processing actually applied (`design.md` § 2.3 and § 5.1)

Order of operations, as executed by `src/data_prep.py`:

1. **Parse the plain-text affinity matrix**, not the `Y` pickle. The pickle is
   third-party executable content; the text matrices carry the same values and can
   be read by eye. The pickle **was** loaded afterwards through a restricted
   unpickler (numpy `ndarray` reconstruction only) purely to assert agreement:
   **shape, NaN mask and all values agree exactly for both datasets** ✔.
2. **Pair ordering preserved.** `pair_id` = the flat index of
   `np.where(~np.isnan(Y))` in row-major order — the exact indexing the published
   fold files use, so those folds remain usable without a translation table.
3. **Label transform.** Davis: `pKd = −log10(Kd/1e9)`. KIBA: value as distributed.
   **The target variable is not standardised** (researcher decision 8(b)).
4. **Canonical SMILES + InChIKey** per drug via RDKit. **0 parse failures** in
   either dataset.
5. **Duplicate entities: recorded, not collapsed.** See § 6 — this is a documented
   deviation from the literal text of `design.md` § 2.3 item 2.
6. **Duplicate pairs: structurally impossible.** The source is a matrix, so each
   (drug ID, target ID) occupies exactly one cell. **0 duplicate pair rows.**
7. **Censoring flag.** Davis gets `is_censored = (pKd == 5)`; **the censored mass is
   kept** (researcher decision 8(a)).
8. **No imputation, no outlier removal, no class balancing, no scaler** is applied
   at this stage. Any feature standardisation is `ml-engineer`'s job and must be fit
   on the training fold only (`design.md` § 5.1 step 4).

### Output files (`experiment/data/processed/`)

| File | Rows | Columns |
|---|---|---|
| `davis_pairs.parquet` (114,521 B) | 30,056 | `pair_id, drug_idx, target_idx, drug_id, target_id, drug_group, target_group, y (float64), y_raw, is_censored` |
| `kiba_pairs.parquet` (557,547 B) | 118,254 | same |
| `davis_drugs.parquet` / `kiba_drugs.parquet` | 68 / 2,111 | `drug_idx, drug_id, smiles_as_distributed, smiles_canonical, inchikey, drug_group, n_pairs` |
| `davis_targets.parquet` / `kiba_targets.parquet` | 442 / 229 | `target_idx, target_id, sequence, seq_len, target_group, n_pairs` |
| `*_drug_tanimoto_ecfp4.npy` | 68² / 2,068² | cached ECFP4 Tanimoto over drug groups |
| `*_target_identity_alnlen.npy`, `*_minlen.npy` | 379² / 229² | cached global-alignment identity over target groups |

`y` is stored as **float64 on purpose**: casting KIBA to float32 collapses 62 of its
2,884 distinct values into ties, which would silently change the normaliser `Z` of
the pinned Concordance Index (`design.md` § 1.3).

---

## 6. Duplicate entities — the most consequential finding of this pass

| | Davis | KIBA |
|---|---|---|
| Drug IDs | 68 | 2,111 |
| **Distinct InChIKeys** | **68** (no duplicates) | **2,068** — 32 groups contain ≥ 2 IDs, covering **75** drug IDs |
| Target IDs | 442 | 229 |
| **Distinct sequences** | **379** — 18 groups contain ≥ 2 IDs, covering **81** target IDs | **229** (no duplicates) |

The largest Davis sequence group holds **15** target IDs: `ABL1`, `ABL1p`,
`ABL1(E255K)`, `ABL1(F317I)`, `ABL1(F317I)p`, `ABL1(F317L)`, `ABL1(F317L)p`,
`ABL1(H396P)`, `ABL1(H396P)p`, `ABL1(M351T)`, `ABL1(Q252H)`, `ABL1(Q252H)p`,
`ABL1(T315I)`, `ABL1(Y253F)` — **all byte-identical sequences.** `EGFR` has a group
of 12, `KIT` 8, `FLT3` 7.

**Why it matters.** A `GroupKFold` grouped on the raw target ID would put
`ABL1(T315I)` in test and `ABL1` in train with a byte-identical protein string: the
"cold-target" condition would be violated 100 % for those entities while every
assertion on IDs still passed. **The splits built here therefore group on the
deduplicated group (`drug_group` / `target_group`), not on the ID.** No pair is
dropped, so pair counts stay comparable to the published ones.

**Label conflicts inside the groups (measured):**

| | cells with > 1 measurement | of which conflicting | median spread | max spread | fraction with zero spread |
|---|---|---|---|---|---|
| Davis (drug, target-group) | 1,224 | 546 | 0.000 | **4.745 pKd** | 55.4 % |
| KIBA (drug-group, target) | 473 | 288 | 0.151 | 2.778 | 39.1 % |

This is **not** a preprocessing bug: the Davis mutants really do bind differently,
but the released sequences do not encode the mutation. It is an **irreducible noise
floor** for any sequence-based model on Davis, and it is worth a sentence in the
Discussion. `design.md` § 2.3 item 3 ("collapse by median") was **not** applied,
because collapsing would change the pair count away from the published 30,056 and
destroy the comparability the whole study rests on. **This is a documented deviation
and needs the researcher's or `experiment-designer`'s confirmation.**

---

## 7. Splits (artefacts on disk)

`experiment/data/splits/` — produced by `src/data_splits.py`, master seed
`20261205`, `MANIFEST.sha256` over all 20 JSON files.

| Manifest | Regime | Folds | Grouping unit |
|---|---|---|---|
| `davis_random_k5.json`, `kiba_random_k5.json` | random | 5 | pair, stratified on 10 y-quantile bins (Davis: censored mass its own stratum) |
| `davis_colddrug_k5.json`, `kiba_colddrug_k5.json` | cold-drug | 5 | `drug_group` |
| `davis_coldtarget_k5.json`, `kiba_coldtarget_k5.json` | cold-target | 5 | `target_group` |
| `davis_ctrl-C1_k3.json`, `kiba_ctrl-C1_k3.json` | A5 control for cold-drug | 3 | pair, inside the parent fold's training drugs |
| `davis_ctrl-C2_k3.json`, `kiba_ctrl-C2_k3.json` | A5 control for cold-target | 3 | pair, inside the parent fold's training targets |

Each manifest stores, per fold: explicit `train_pairs` / `val_pairs` / `test_pairs`
index lists, the entity-group lists for both sides, and the achieved fractions.
Each has a sibling `*.audit.json` with every assertion. **Training code must load
these files and must never regenerate a split.**

Entity-level folds use longest-processing-time-first bin packing with a seeded
tie-break (`design.md` § 4.2) rather than `sklearn.GroupKFold`: the shuffled sklearn
variant left Davis cold-target and KIBA cold-target outside the ±2 pp tolerance
(measured deviations up to −2.6 pp); LPT brings every fold inside ±0.9 pp.

### Audit result — all checks pass

`data/splits_audit.json` → `ALL_MAIN_MANIFESTS_PASS = true`.

| Manifest | test-fold sizes | Σ = dataset | partition exact | cold condition | max |deviation| from nominal |
|---|---|---|---|---|---|
| davis random | 6012, 6011, 6011, 6011, 6011 | 30,056 ✔ | ✔ | n/a | 0.003 pp |
| davis cold-drug | 6188, 6188, 6188, 5746, 5746 | 30,056 ✔ | ✔ | **holds (0 overlaps, group *and* ID)** | 0.92 pp |
| davis cold-target | 6052, 6052, 5984, 5984, 5984 | 30,056 ✔ | ✔ | **holds** | 0.25 pp |
| kiba random | 23651 ×4, 23650 | 118,254 ✔ | ✔ | n/a | 0.001 pp |
| kiba cold-drug | 23645, 23655, 23655, 23655, 23644 | 118,254 ✔ | ✔ | **holds** | 0.010 pp |
| kiba cold-target | 23653, 23642, 23653, 23653, 23653 | 118,254 ✔ | ✔ | **holds** | 0.008 pp |

Per fold the audit records 0 overlapping pair indices between train/val/test, union
= the whole dataset, and for the cold regimes **zero** test entities (by group and
by raw ID) appearing anywhere in train or validation.

Entity counts per fold (train / val / test):

| | drug groups | target groups |
|---|---|---|
| Davis cold-drug | 46–47 / 8 / 13–14 | 379 / 379 / 379 |
| Davis cold-target | 68 / 68 / 68 | 265–266 / 37–40 / 74–77 |
| KIBA cold-drug | 1417–1418 / 237 / 413–414 | 229 / 220–225 / 228–229 |
| KIBA cold-target | 2068 / 1719–2040 / 2021–2066 | 157–158 / 26 / 45–46 |

**Known issue with the A5 control manifests.** `design.md` § 8.2 specifies the
construction (pool = the parent cold fold's training pairs, then hold out a random
20 % as test) *and* claims the resulting training-pair count is "matched exactly on
Davis". Those two statements are arithmetically incompatible: carving test and
validation out of the same pool leaves the control with ≈ 68.6 % of the parent's
training pairs (Davis cold-drug: 13,942 vs 20,332; KIBA: 55,603 vs 81,087). The
manifests were built to the stated recipe and record
`SIZE_MATCH_EXACT = false` plus the achieved ratio. **`experiment-designer` must
decide how to repair the matching before A5 is run** (the obvious fix is to compare
against a cold fold whose training set is subsampled to the same count).

---

## 8. Descriptive train/test proximity (`design.md` § 5.3) — descriptive only

Method: ECFP4 (Morgan r = 2, 2048 bits, RDKit) Tanimoto between drug groups; global
Needleman–Wunsch identity (Biopython `PairwiseAligner`, BLOSUM62, gap open −10,
extend −0.5) between target groups; nearest training neighbour per test entity.
Full square matrices, **no sampling, no detection floor**. Runtime: 71,631 Davis
alignments in 73 s and 26,106 KIBA alignments in 29 s on 8 processes. Thresholds are
`design.md`'s: Tanimoto ≥ 0.50, identity ≥ 50 %.
Results: `results/leakage_descriptive.csv`, `results/leakage_nn_values.parquet`,
figure `results/figures/eda_similarity_ecdf.png`.

Mean over the 5 folds of each cell:

| dataset | regime | median NN Tanimoto (test→train drug) | % test drugs ≥ 0.50 | median NN identity (test→train target) | % test targets ≥ 50 % | % test **pairs** where both sides ≥ threshold |
|---|---|---|---|---|---|---|
| Davis | random | **1.000** | **100.0** | **100.0** | **100.0** | **100.0** |
| Davis | cold-drug | 0.310 | 14.8 | 100.0 | 100.0 | 14.8 |
| Davis | cold-target | 1.000 | 100.0 | 46.80 | 41.5 | 39.8 |
| KIBA | random | **1.000** | **100.0** | **100.0** | **100.0** | **100.0** |
| KIBA | cold-drug | 0.678 | **72.3** | 100.0 | 100.0 | 71.7 |
| KIBA | cold-target | 1.000 | 100.0 | 46.34 | 43.7 | 49.8 |

Reference (train↔train, self excluded): median NN Tanimoto **0.297** on Davis and
**0.717** on KIBA; median NN identity **50.7 %** on Davis and **52.4 %** on KIBA.

Three things to carry forward, stated without any link to performance (that link is
out of scope by `profile.md`):

1. **`design.md` § 10 risk R7's sanity check passes.** Random-split NN similarity is
   visibly and uniformly higher than the cold splits. The splits are not buggy.
2. **KIBA "cold-drug" is only weakly cold chemically.** ~72 % of held-out KIBA drugs
   still have a training molecule at Tanimoto ≥ 0.5 — against ~15 % on Davis. KIBA
   contains large analogue series, so excluding a molecule does not exclude its
   chemotype.
3. **Neither "cold-target" split is homology-clean.** 41–44 % of held-out targets
   still have a ≥ 50 %-identity training neighbour, because both panels are kinases.
   Any statement about "unseen targets" must say "unseen target, not unseen family".

**Not computed:** a quantitative leakage → inflation relationship. Deliberately out
of scope (`profile.md`, `design.md` § 5.2).

---

## 9. Reproducing this card

```powershell
$py = "$env:USERPROFILE\envs\research\Scripts\python.exe"
$proj = "D:\ResearchSystem\projects\dti-deep-learning"
& $py -I "$proj\experiment\src\data_prep.py"  --datasets-root D:\ResearchSystem\datasets --out-dir "$proj\experiment\data\processed" --report-dir "$proj\experiment\data"
& $py -I "$proj\experiment\src\data_splits.py" --processed-dir "$proj\experiment\data\processed" --out-dir "$proj\experiment\data\splits"
& $py -I "$proj\experiment\src\data_leakage.py" --processed-dir "$proj\experiment\data\processed" --splits-dir "$proj\experiment\data\splits" --out-dir "$proj\experiment\results" --cache-dir "$proj\experiment\data\processed" --workers 8
& $py -I "$proj\experiment\src\data_eda.py" --processed-dir "$proj\experiment\data\processed" --results-dir "$proj\experiment\results" --leakage-parquet "$proj\experiment\results\leakage_nn_values.parquet"
```

**File-name collision warning.** `ml-engineer` wrote its own `src/splits.py`,
`src/leakage_descriptive.py` and `src/data.py` into the same directory while this
pass was running, overwriting the curator's `splits.py` and
`leakage_descriptive.py`. The curator's versions survive as **`src/data_splits.py`**,
**`src/data_leakage.py`** and **`src/data_eda.py`** (plus `src/data_prep.py`, which
was not touched), and every artefact in `data/splits/`, `data/processed/`,
`results/leakage_*` and `results/figures/eda_*` listed in this card was produced by
those files. **The orchestrator must decide which implementation is authoritative
before any training run**, because two different split generators writing to
`data/splits/` would silently invalidate the "folds identical across all settings"
guarantee that `design.md` § 4.3 depends on.

Environment: Python 3.12.10 · numpy 2.5.5 · polars 2.2.0 · pyarrow 26.0.1 ·
scikit-learn 1.9.1 · RDKit 2026.09.3 · scipy 1.18.1 · matplotlib 3.11.2 ·
**biopython 1.88 (installed by this pass; 2.7 MB)** · Windows 11 (10.0.26300).
No GPU was used; no model weights were downloaded; `HF_HOME` / `TORCH_HOME` were
not needed.
