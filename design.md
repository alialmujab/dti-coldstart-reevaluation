# Experiment Design — Cold-start re-evaluation of deep learning models for drug–target affinity prediction on Davis and KIBA

- **Project:** `dti-deep-learning`
- **Author of this document:** `experiment-designer`, 2026-12-05
- **Locked title / scope:** `projects/dti-deep-learning/profile.md` § `Title`, § `Locked scope`
- **Inputs read:** `researcher-profile.md`, `profile.md`, `literature.md` (94 refs), `reports/contested-refs.md`, `templates/cs-experiment-checklist.md`
- **Status:** protocol approved by the researcher 2026-12-05 (`profile.md` § Protocol approval). **Revision 2 (2026-12-07) repairs § 8.2 and needs one new budget acknowledgement (§ 13 item 10).**

---

## Changelog

### Revision 2 — 2026-12-07 (`experiment-designer`)

| # | Change | Why / source |
|---|---|---|
| C1 | **§ 8.2 (A5 confound control) completely rewritten.** The previous recipe was internally contradictory: it required the control's training pool to be the parent cold fold's training pairs *and* the control's training-pair count to be "matched exactly". Carving test + validation out of that pool leaves 68.57 % of the parent count (measured: Davis cold-drug 13,942 vs 20,332; KIBA 55,603 vs 81,087). The repaired definition uses a **shared evaluation set** and three arms, two of which are free. | Proved by `dataset-curator`'s actual run: `data/splits_audit.json`, `data/splits/*_ctrl-C*_k3.audit.json` (`SIZE_MATCH_EXACT = false`, ratio 0.6857), `data/data-card.md` § 7 "Known issue". Feasibility of the repair measured locally, see § 8.2.4 |
| C2 | **The additive identity is restored, with a changed meaning.** `novelty + diversity = total` now holds **exactly by construction** because all three arms are scored on the *same* evaluation pairs — but the "total" it decomposes is a **shared-evaluation-set total**, which is *not* numerically the same as the main table's between-regime gap. § 8.4 rewritten accordingly. | Design consequence of C1; stated explicitly rather than assumed |
| C3 | **New § 8.2.4: per-dataset feasibility.** On Davis every drug has degree exactly 442, so exact matching of pair count *and* distinct-entity count is **provably impossible** and the residual deficit equals the evaluation-set size. On KIBA degree heterogeneity makes exact matching feasible on all folds with large slack. A small matched-size cold arm is therefore added **on Davis only**. | Measured on the real split manifests (numbers in § 8.2.4) |
| C4 | **New § 8.5: file specification for the A5 manifests** (key names, per-arm contents, assertions) plus the configuration-file contract, because the matching parameters must be configurable and not hard-coded in `src/a5_control.py`. | Hand-off requirement for `ml-engineer` |
| C5 | **§ 2.3 items 2–3 rewritten to match what was actually executed**: duplicate entities are *grouped and split on the group*, **not collapsed**, and duplicate cells are **not** median-collapsed. The deviation is **approved** (reasoning in § 2.3). | `data-card.md` § 5 item 5 and § 6; Davis has 442 target IDs but **379 distinct sequences** (15 byte-identical `ABL1*` IDs, 12 `EGFR`, 8 `KIT`, 7 `FLT3`; 81 IDs in 18 groups), KIBA 2,111 drug IDs → 2,068 InChIKeys |
| C6 | **New § 2.5: irreducible label-noise ceiling**, with the exact definition, the locally measured values, and where it must appear in the Results. | Conflict statistics measured by `dataset-curator` (`data-card.md` § 6); the ceiling itself measured here (§ 2.5), script in § 2.5.4 |
| C7 | **GraphDTA year corrected to 2021** (Bioinformatics 37:1140–1147) wherever this document said 2020. | CrossRef, verified live 2026-12-05, `data-card.md` § 3 |
| C8 | **New § 11.0: locally measured floors.** Constant-predictor MSE — Davis **0.8005** (all pairs), Davis **1.0963** (non-censored subset), KIBA **0.7005** — labelled as *measured here*, not quoted. Every MSE in the paper must be printed next to the corresponding floor. | Measured, § 11.0 |
| C9 | **Budget revised 24.7 → ≈ 25.4 GPU hours** (+0.73 h, +3.0 %), entirely from the Davis matched-size cold arm of C3. **Not** pre-approved; § 13 item 10 states the zero-cost alternative. | § 9.2, § 9.4 |

Nothing in `profile.md` § Locked scope is widened by this revision: no new dataset, no new model, no new metric family. The A5 control changes *how* its runs are constructed, not how many settings are trained (one new arm per cell, as before, plus 12 short Davis runs).

---

> **Evidence discipline for this document.** Every performance number quoted below is marked with the tool call that returned it. Where no trustworthy text was retrieved, the cell reads `not retrieved` and **must not be replaced by a remembered value**. See § 11 for the full provenance table and § 11.4 for a transparency note on why Lacuna's benchmark endpoint could not be used.

---

## 0. Honest statement of the contribution

This is a **re-evaluation study, not a new method**. There is no new architecture, no new loss, no new optimiser. A reviewer will say so, and we should say it first.

What makes it publishable at the Q2/Q3 level the researcher has accepted (`profile.md` § Journal expectation), and what each element answers:

| Element | Why it is not "just re-running known models" |
|---|---|
| **Equal tuning budget across deep models, shallow baseline and single-view controls** (§ 6) | #39 (Agboola 2026) reports RF-ECFP4 beating its own deep model under cold-drug LOO (median AUC 0.924 vs 0.762). That claim is only sound if the budgets were matched. No retrieved paper documents a matched budget. We do. |
| **Matched-size / matched-diversity random control** (§ 8, C1/C2) | Separates *entity novelty* from *less training data / fewer distinct entities*. **No paper among the 94 in `literature.md` reports this control.** It is the single most likely reviewer objection to any "cold-start collapse" claim. |
| **Rank-stability across splits on the inherited Davis/KIBA benchmarks** (RQ5) | #57 (Chung et al. 2026, arXiv:2610.03456) established rank instability under distribution shift (τ = 0.79 / 0.39 / −0.55 / −0.64) but **explicitly refuses to use Davis and KIBA**, calling them kinase-focused and limiting (verified verbatim, `reports/contested-refs.md` § ج). Our study measures the same phenomenon on exactly the benchmarks on which the field's headline numbers were earned. |
| **ligand-only / target-only controls on standard Davis/KIBA** | #53 (Kanakala 2023) proves these are *the* diagnostic for dataset artefacts; Atas Guvenilir & Doğan (2023) ran them but on ChEMBL protein-family sets and mDavis, **not** on standard Davis/KIBA (`contested-refs.md` § ب.4). |
| **Full per-fold release + one run-id per published number** | Required by rule 2 of the system and by the Q1 checklist; also lets a later paper reuse the splits. |

**What this design will NOT claim:** it will not claim a quantitative leakage→inflation function (deliberately out of scope, `profile.md`), will not claim a new SOTA, and will not claim that "deep learning does not work for DTA" — only what the measured deltas, under matched budget and the C1/C2 confound control, support.

---

## 1. Task formulation and metric definitions

### 1.1 Task

Let `d` be a drug given as a SMILES string and `t` a target given as an amino-acid sequence. The task is **scalar regression**:

```
ŷ = f_θ(d, t),    ŷ ∈ ℝ
```

- **Davis:** `y = pKd`, obtained from the dissociation constant Kd in nM by
  `pKd = −log10(Kd / 1e9)`
  (verbatim from the DeepGS source, attributing the transform to Öztürk et al. 2018 / Tang et al. 2014 — Lacuna `get_paper(art_f93a046ef0454e898c0ccbd900843224, fulltext)`).
- **KIBA:** `y =` the KIBA score **exactly as distributed in the DeepDTA release** (an integrated Ki/Kd/IC50 bioactivity score, originating in Tang et al. 2014, `10.1021/ci400709d`, further processed as described by Öztürk et al. 2018). **We do not re-derive it.** Confirming the exact transformation sentence from the DeepDTA paper itself is a task for `dataset-curator` (§ 2.4, item V3).

Training objective for all neural settings:

```
L_MSE = (1/N) Σ_{i=1..N} (ŷ_i − y_i)²
```

(verbatim form, same source.)

**Target variable is NOT standardised.** We predict pKd / KIBA score in their native units so that our MSE is on the same scale as every published Davis/KIBA MSE. If any model needs a scaled target for optimisation stability, the scaler is fit **on the training fold only** and predictions are inverse-transformed before any metric is computed (§ 5).

### 1.2 Primary metric — MSE

`MSE` as above, computed on the held-out test pairs of a fold, in native affinity units. Lower is better. Primary because it is the metric every Davis/KIBA paper reports and because the task is regression.

### 1.3 Concordance Index — one pinned definition

CI is reported inconsistently across papers (tie handling and the normaliser differ). **We pin the Öztürk et al. 2018 definition, in the exact algebraic form retrieved verbatim from the DeepGS source:**

```
CI = (1/Z) · Σ_{ y_i > y_j }  ζ( f_i − f_j )

           ⎧ 1    , b > 0
ζ(b)   =   ⎨ 0.5  , b = 0
           ⎩ 0    , b < 0

Z = the number of drug–target pairs with different binding-affinity values
```

Source, verbatim: *"It is computed as CI = (1/Z) Σ_{y_i>y_j} ζ(f_i − f_j) and ζ(b)={1, b>0; 0.5, b=0; 0, b<0}, where Z is a normalization constant that equals the number of drug-target pairs with different binding affinity values"* — Lin et al. 2020, DeepGS (`10.3233/faia200232`, arXiv:2003.13902), retrieved via Lacuna `get_paper(view="fulltext")`, where it is attributed to `ozturk2018deepdta`.

Three consequences that **must be written into the paper's Methods**, because they are where cross-paper comparisons silently break:

1. **Comparable ground-truth pairs (`y_i = y_j`) are excluded from `Z`.** This is decisive on Davis, where **20,931 of 30,056 pairs carry pKd = 5** (reported from Öztürk et al. 2018, quoted inside the DeepGS source). Any implementation that counts tied-label pairs in `Z` will produce a different number on the same predictions.
2. **Tied predictions score 0.5**, not 0 and not 1.
3. **CI is computed globally over all test pairs of the fold**, not averaged per target. We additionally report **per-target CI** (and per-drug CI) as a secondary breakdown, because #56 (PLABench 2026) documents "severe target-dependent variability" that aggregate metrics hide.

Implementation requirement: an O(n log n) implementation (merge-sort / BIT inversion count with tie correction), **validated against a brute-force O(n²) reference on a 2,000-pair random subsample of each test fold**, with the agreement assertion logged in the run directory. We additionally report **Kendall τ-b**, whose tie handling is standardised, so that readers can compare our ranking quality across papers regardless of which CI convention those papers used (risk R3, § 10).

### 1.4 Pearson and Spearman

```
r      = Σ(y_i − ȳ)(ŷ_i − ŷ̄) / sqrt( Σ(y_i − ȳ)² · Σ(ŷ_i − ŷ̄)² )
ρ      = r applied to rank(y) and rank(ŷ)   (average ranks for ties)
```

Both over the fold's test pairs; both also reported per target and per drug (medians + IQR).

### 1.5 Secondary metrics

| Metric | Formula / note | Why |
|---|---|---|
| RMSE | `sqrt(MSE)` | native-unit interpretability |
| MAE | `(1/N)Σ|ŷ−y|` | robust to the pKd = 5 mass |
| `r_m²` | `r² · (1 − sqrt(r² − r_0²))`, `r_0²` = squared correlation without intercept; acceptable if `r_m² ≥ 0.5` (verbatim, DeepGS source) | reported by almost every Davis/KIBA paper → needed for comparability |
| Kendall τ-b | standard | CI-convention-robust ranking (§ 1.3) |
| MSE on the non-censored subset | Davis only, pairs with `pKd > 5` | Davis is dominated by the censored non-binder mass; a model can win on MSE without ranking real binders. See § 8/A4. |

**Deliberately not used:** AUPR / AUROC / MCC. They require binarising the affinity (Davis at pKd 7, KIBA at 12.1 — both thresholds retrieved verbatim from the DeepGS source, attributed to Öztürk et al. 2018). Binarising adds a threshold hyperparameter and a second task to defend. The locked scope is a regression study. The thresholds are recorded here only so a later paper can binarise consistently.

---

## 2. Data

### 2.1 What is needed (hand-off specification for `dataset-curator`)

| Field | Davis | KIBA |
|---|---|---|
| Task | affinity regression | affinity regression |
| Required pair count | **30,056** | **118,254** |
| Drugs × targets | **68 × 442** | **2,111 × 229** |
| Label | pKd (log Kd) | KIBA score as distributed |
| Per-drug payload | canonical SMILES | canonical SMILES |
| Per-target payload | full amino-acid sequence (one-letter) | full amino-acid sequence |
| Identifiers to preserve | PubChem CID / drug index, UniProt accession or gene+mutation label | same |
| Matrix density | 68 × 442 = 30,056 → **the matrix is complete (100 % dense)** | 2,111 × 229 = 483,419 possible vs 118,254 observed → **24.5 % dense** |
| Minimum acceptable size | exact counts above; any deviation > 0.5 % must be reported, not silently accepted | same |
| Download size | both datasets together **< 50 MB** | — |

The density difference is not trivia: it drives the split construction in § 4.2 and the confound argument in § 8.

### 2.2 Source, in priority order

1. **Primary: the DeepDTA release** (Öztürk, Özgür & Ozkirimli 2018, `10.1093/bioinformatics/bty593`; data files `Y`, `ligands_can.txt`, `proteins.txt` plus the published fold files). Chosen as primary because it preserves the *exact* preprocessing that every number in `literature.md` § 4a was measured on, including the published 6-fold index files needed for the calibration replication in § 10 R6. The DeepGS source documents the reference protocol verbatim: *"We randomly split the datasets into 6 subsets with the equal size, and used five of them for training and the remaining one for testing. For Davis dataset, we use the Kd values transformed into log space, pKd … For KIBA dataset … we use the value (i.e., KIBA-values) in matrix as the binding affinity value."*
2. **Cross-check: Therapeutics Data Commons** (`tdc.multi_pred.DTI`, names `DAVIS` and `KIBA`; Huang et al. 2021, arXiv:2102.09548 = `literature.md` #62), used **only** to verify pair/entity counts and SMILES/sequence agreement. Disagreements are logged in the data card, not resolved by preference.
3. **Provenance citations, mandatory in the paper:** Davis et al. 2011 `10.1038/nbt.1990` (#64) for Davis; Tang et al. 2014 `10.1021/ci400709d` (#65) for KIBA. `literature.md` § 5 flags both as "must be cited for any Davis experiment".

Storage: `D:\ResearchSystem\datasets\davis-kiba\` (downloaded once; `experiment/data/raw/` holds only a link + manifest), per the storage rule in `CLAUDE.md`. Record SHA-256 of every raw file in `experiment/data/data-card.md`.

### 2.3 Cleaning, in this order, each step logged with counts

1. **Canonicalise SMILES** with RDKit; compute InChIKey per drug.
2. **Duplicate entities.** Collapse drugs sharing an InChIKey; collapse targets with byte-identical sequences. Report how many collapses occurred. #39 (Agboola 2026) obtained **25,772 unique Davis pairs with zero duplication** after its own cleaning, versus the canonical 30,056 — so a non-zero collapse count is expected and must be reported rather than hidden.
3. **Duplicate pairs / label conflicts.** If one (drug, target) carries more than one `y`, record the count and the spread, and collapse by median. Label conflicts are exactly what #49 (Schuh et al. 2026, `10.1039/d6sc01799a`) found pervasively across 50+ dataset configurations.
4. **Censoring flag.** Add a boolean `is_censored` column for Davis (`pKd == 5`), used by the A4 analysis.
5. **Do NOT drop the censored mass.** Dropping it would make our MSE incomparable to every published number. (Atas Guvenilir & Doğan's *mDavis* does filter pKd = 5 — a legitimate but *different* dataset, and explicitly out of our locked scope.)

### 2.4 Verification items the curator must answer in writing

- **V1** — do the retrieved files reproduce 30,056 / 118,254 pairs and 68 × 442 / 2,111 × 229 entities exactly?
- **V2** — is the count of Davis pairs at pKd = 5 equal to **20,931**? (That figure is what the DeepGS source reports from Öztürk et al. 2018; confirming it on our copy is a cheap integrity check that we have the standard version.)
- **V3** — quote, from the DeepDTA paper's own text, the sentence describing the KIBA value transformation, and record it in the data card. We are currently relying on a third-party restatement.
- **V4** — license and redistribution terms for both releases.
- **V5** — sequence length distribution and SMILES length distribution (needed to fix the truncation lengths in § 3).

---

## 3. Settings under test (3 models + 3 controls = 6 settings; scope-locked)

All six are trained and evaluated under the **identical** split manifests, identical metric code, identical tuning budget (§ 6).

| # | Setting | Drug view | Target view | Reference |
|---|---|---|---|---|
| M1 | **DeepDTA** | CNN over label/one-hot-encoded SMILES characters | CNN over label-encoded amino-acid sequence | #1, `10.1093/bioinformatics/bty593` |
| M2 | **GraphDTA (GIN)** | GIN over the RDKit molecular graph (atoms = nodes, bonds = edges) | CNN over label-encoded sequence | #4, `10.1093/bioinformatics/btaa921` |
| M3 | **MLP on ECFP4 + AAC** | ECFP4 (Morgan radius 2, 2048 bits, RDKit) | 20-dim amino-acid composition (AAC) | standard shallow-feature neural baseline |
| C1 | **Random Forest on ECFP4** | ECFP4 only (2048 bits) | — *(none; see note)* | #39 precedent: RF-ECFP4 beat the deep model under cold-drug LOO |
| C2 | **ligand-only** | ECFP4 + AAC-free MLP, drug features only | **zero / absent** | #53, #55 (a ligand-only model reached r = 0.66 on FEP+); Atas Guvenilir & Doğan's `only-ecfp4` |
| C3 | **target-only** | **zero / absent** | AAC only | Atas Guvenilir & Doğan's target-feature-only analysis |

**Three specification decisions that must be settled before coding** (they appear again in § 13):

- **(a) C1 feature set.** The locked scope says "Random Forest on ECFP4". Taken literally, C1 sees no target information at all and is therefore *identical in information* to C2 (ligand-only) with a different learner — which makes it uninformative on cold-target. **Recommendation: run C1 in two variants at negligible cost** — `C1a = RF(ECFP4)` exactly as the scope states, and `C1b = RF(ECFP4 ‖ AAC)`, the information-matched counterpart of M3. C1b is the baseline that can actually be compared to M3 and that answers "does RF close the gap". RF is CPU-only, so the extra variant costs **zero GPU hours** (§ 9). This is a scope addition and needs explicit approval.
- **(b) Architecture provenance.** M1 and M2 are re-implementations following the published descriptions, **not** the original authors' code (which we cannot audit for leakage and which pins old framework versions). Published hyperparameters are used only as the *centre* of our search space (§ 6). This must be stated plainly in the paper, with the calibration replication of § 10 R6 as evidence that the re-implementation is in the right regime.
- **(c) Truncation lengths.** Fixed from the retrieved DeepDTA configuration as reported in the DeepGS source: Davis — drug 85, protein 1200; KIBA — drug 100, protein 1000. Applied identically to M1 and M2's protein branch. Rationale for not tuning them: DeepGS's own sensitivity analysis found the performance gap between protein length 1000 and 2000 "not so obvious" while 500 → 1000 was large, i.e. anything above the mean sequence length is adequate; spending tuning budget here would buy nothing and would break the equal-budget guarantee.

---

## 4. Splits — operational definitions

### 4.1 The three regimes

Let `P` be the set of observed pairs, `D` the drug set, `T` the target set. For a partition into train / val / test:

**Random (pair-level).** `P` is partitioned at the pair level. Drugs and targets may appear in all three subsets. Stratified on `y` using 10 quantile bins; for Davis the censored mass (`pKd == 5`) forms its own bin so that the censored fraction is identical across subsets.

**Cold-drug.** `D` is partitioned into `D_tr, D_va, D_te`, pairwise disjoint. Then
```
P_tr = { (d,t) ∈ P : d ∈ D_tr },  P_va = { (d,t) : d ∈ D_va },  P_te = { (d,t) : d ∈ D_te }
```
**Operational guarantee:** no drug that appears in *any* test pair appears in *any* training or validation pair, in any role. Targets overlap freely and deliberately — that is what distinguishes cold-drug from cold-pair, which is out of scope.

**Cold-target.** Identical, with `T` partitioned instead of `D`. No target appearing in any test pair appears in any train/val pair; drugs overlap freely.

**Assertions run before any training** and logged in `splits/<manifest>.audit.json`:
`D_te ∩ (D_tr ∪ D_va) = ∅` for cold-drug; `T_te ∩ (T_tr ∪ T_va) = ∅` for cold-target; `P_tr ∩ P_te = ∅` for all three; union of the three equals `P`. A failed assertion aborts the run.

### 4.2 Keeping pair proportions balanced when the unit is an entity

- **Davis is a complete matrix** (68 × 442 = 30,056 exactly). Every drug has exactly 442 pairs and every target exactly 68. Therefore an entity-level split in the ratio *k* automatically produces a pair-level split in the same ratio *k*. **No balancing heuristic is needed for Davis**, and the pair-count confound is structurally absent (§ 8).
- **KIBA is 24.5 % dense**, so entity degrees vary and a naive entity split distorts the pair ratio. Construction: sort entities by degree descending and assign greedily, each entity going to the subset with the largest current deficit relative to its target pair share (longest-processing-time-first bin packing), with ties broken by the fixed RNG. Then **assert** that each subset's achieved pair fraction is within **±2 percentage points** of its nominal share, and **write the achieved fractions into the manifest** so the paper reports what was actually built rather than what was intended.

### 4.3 Hold-out vs k-fold — and the Davis 68-drug problem

Davis has only **68 drugs**. A single cold-drug hold-out puts ~14 drugs in test. Two things go wrong:

1. The variance of the result is dominated by *which* 14 drugs happened to land in test, and
2. with a single fixed split, "5 random seeds" only re-shuffles weight initialisation — **it measures the wrong variance entirely** and would let us publish a deceptively tight ± SD. This is precisely the failure #39 avoided by going to leave-one-out over 88 folds.

**Recommendation: replace "5 seeds on one split" with "5-fold cross-validation, one seed per fold", for all three split regimes.**

| Regime | Fold construction | Unit |
|---|---|---|
| random | stratified `KFold(5)` over pairs | pair |
| cold-drug | `GroupKFold(5)`, groups = drug | drug |
| cold-target | `GroupKFold(5)`, groups = target | target |

Within each fold: the held-out block is the **test** set; a further 1/7 of the remaining entities (or pairs) is carved out as **validation**, again respecting the grouping — giving ≈ 70 / 10 / 20 train/val/test. Validation entities are *also* unseen in training, so early stopping and model selection are themselves done under the cold regime (otherwise the selection step leaks the cold condition away).

Why this is strictly better and **costs nothing extra**:

- 5 folds = 5 trainings per (setting × dataset × regime) — **the same run count as 5 seeds**;
- every drug (and every target) is held out exactly once, so no entity is wasted and no entity is over-counted;
- the reported SD is **fold-to-fold = split-identity variance**, which is the dominant and scientifically relevant source of variability, not initialisation noise;
- folds are **identical across all six settings**, so every model comparison is exactly paired — a precondition for the paired statistics in § 7;
- the random regime now uses the same machinery, so the three regimes differ in *one* factor only (the grouping unit), which is what makes the comparison interpretable.

**Honest limitation to state in the paper:** with 5 folds a fold-level paired Wilcoxon test cannot reach p < 0.05 (its two-sided minimum at n = 5 is 0.0625). That is why fold-level tests are *secondary* here and the primary inference is a grouped bootstrap (§ 7).

**Budget impact:** none relative to the locked "5 seeds" plan. Initialisation variance is, however, no longer measured; if the researcher wants it, the cheapest add-on is 3 extra seeds for **M1 and M2 on fold 1 only** (4 extra runs, ≈ 50 min) reported as a footnote. Recommended as a footnote, not as a factor.

### 4.4 Split manifests are artefacts, not code

Splits are generated **once**, by a dedicated script, with a fixed master seed, and written to disk:

```
experiment/data/splits/
  davis_random_k5.json        kiba_random_k5.json
  davis_colddrug_k5.json      kiba_colddrug_k5.json
  davis_coldtarget_k5.json    kiba_coldtarget_k5.json
  davis_ctrl-C1_k3.json       kiba_ctrl-C1_k3.json      (§ 8, matched-size controls)
  davis_ctrl-C2_k3.json       kiba_ctrl-C2_k3.json
  MANIFEST.sha256
```

Each file holds, per fold, the explicit **entity-ID and pair-index lists** for train/val/test, plus the achieved pair fractions and the audit assertions. Training code **loads** a manifest and never regenerates one. Every run records the manifest path **and its SHA-256** in `config.json`, so a silently changed split is detectable after the fact.

---

## 5. Procedural leakage prevention

### 5.1 Fixed order of operations

```
1  load raw  →  canonicalise SMILES / sequences
2  dedupe entities (InChIKey, exact sequence)  →  resolve duplicate pairs by median
3  BUILD AND WRITE SPLIT MANIFESTS          ← split happens HERE, before anything is fitted
4  for each fold: fit every data-dependent transform on the TRAIN SUBSET ONLY
5  encode / featurise
6  train with early stopping on the VALIDATION subset only
7  touch the test subset exactly once, at the end, for metrics
```

Step 4 in detail. Transforms that are **deterministic per entity** and therefore carry no leakage risk: ECFP4 (a pure function of the molecule), AAC (a pure function of the sequence), label/one-hot encoding of characters, molecular-graph construction. Transforms that **must be fit on train only**: any feature standardisation of the AAC / descriptor block (`μ, σ` from the training rows), any variance or correlation filtering, any target scaling (if adopted at all — § 1.1), and the character vocabulary for M1/M2 (characters unseen in training map to an `<unk>` index; the vocabulary is **not** built over the full dataset). This last point is small but real: building the SMILES/amino-acid alphabet over the whole dataset is a textbook minor leak and reviewers of evaluation-integrity papers look for it.

### 5.2 What is explicitly NOT done

Per the locked scope: **no quantitative leakage→inflation function.** We do not regress performance inflation on similarity, do not fit a leakage coefficient, and do not report any such model. That belongs to the full paper. § 5.3 is **descriptive only**.

### 5.3 Descriptive leakage characterisation (scope-locked: descriptive only)

Computed once per (dataset × regime × fold), from the manifests, with **no model involved**:

| Quantity | Method | Output |
|---|---|---|
| Drug-side train↔test proximity | For every test drug, Tanimoto similarity (ECFP4, Morgan r = 2, 2048 bits, RDKit) to **every** training drug; keep the nearest-neighbour value and the full distribution | ECDF + violin per regime; median NN-Tanimoto; **% of test drugs with NN-Tanimoto ≥ 0.5** |
| Target-side train↔test proximity | For every test target, pairwise **global** sequence alignment identity against every training target (Needleman–Wunsch; EMBOSS Needle or Biopython `PairwiseAligner` with EMBOSS-equivalent parameters) | ECDF + violin; median NN-identity; **% of test targets with NN-identity ≥ 50 %** |
| Within-split baselines | Same statistics for train↔train and test↔test, as reference distributions | three curves per panel |

Threshold justification: the 0.5 Tanimoto and ~50 % identity (UniRef50-level) cut-offs are the ones used by Atas Guvenilir & Doğan (2023) `10.1186/s13321-023-00689-w`, verified in full text (`contested-refs.md` § ب.1), where they yield the explicit statement that *"at least 95 % of proteins and 60 % of compounds in test sets are found to be similar to the ones in their respective train sets"* under random splits. Using their thresholds makes our Davis/KIBA figures directly comparable to their ChEMBL-family figures. We additionally report the **full distribution**, not just the binary fraction — their stated limitation.

Feasibility: 68² and 2,111² Tanimoto computations are trivial; 442² and 229² global alignments are ≈ 98k and ≈ 52k alignments, minutes on 10 CPU cores. **No sampling and no detection floor is needed**, which is a concrete improvement over the 10 %-compound-sample, 0.1-floor approximation Atas Guvenilir & Doğan had to accept.

Also reported descriptively, because #55 (Mattsson & Walters 2026) shows leakage survives below 0.2 identity via "target mirroring": for each regime, the fraction of test *pairs* whose drug **and** target both have a high-similarity training neighbour. Still descriptive; no inflation model.

---

## 6. Equal-budget hyperparameter tuning (a soundness requirement, not a nicety)

**The problem.** The headline of this paper is a comparison in which a cheap model may win. If the deep models were tuned less thoroughly than RF, the entire conclusion collapses. #57 shows that architecture *rankings* are unstable under distribution shift (τ as low as −0.64), which makes an unequal budget not merely untidy but fatal.

**The protocol.**

| Element | Specification |
|---|---|
| Searcher | Optuna, TPE sampler, fixed sampler seed (`seed = 20261205`) |
| **Trials per cell: `B = 12`** | identical for all six settings, no exceptions |
| Tuning cell | **(dataset × regime × setting)** — tuning is repeated for each split regime |
| Data used | **fold 1 only**; objective = **validation** MSE of fold 1; the test subset is never touched during tuning |
| Trial cost cap | 25 % of the maximum epoch budget, early stopping patience 5; on KIBA, trials run on a **fixed 40 % stratified subsample of the training subset** (identical subsample for all settings) |
| Selection | best validation MSE; the winning configuration is **frozen** and reused unchanged for folds 2–5 |
| Logging | the full Optuna study (all 12 trials, all values) is saved per cell to `runs/hpo/<cell>/study.db` and summarised in the paper's supplement |

**Why tuning is repeated per regime** (and not once globally): the optimal capacity and regularisation under cold-start genuinely differ from the random-split optimum. Tuning only on the random split and then transferring would guarantee the deep models look worse under cold-start for a reason that has nothing to do with generalisation — the first thing a competent reviewer would ask.

**Structurally matched search spaces.** Every setting gets **exactly four** tunable hyperparameters, one drawn from each of the same four logical categories. This is what "equal budget" means operationally — equal trial count *and* equal degrees of freedom.

| Category | M1 DeepDTA | M2 GraphDTA | M3 MLP | C1 RF | C2 ligand-only | C3 target-only |
|---|---|---|---|---|---|---|
| **1. Capacity** | n filters {32,64,96,128} | GIN hidden {64,128,256} | hidden {256,512,1024} | `n_estimators` {100,200,300,(500 Davis)} | hidden {256,512,1024} | hidden {64,128,256} |
| **2. Learning rate / regularisation strength** | lr log-U[1e-4, 3e-3] | lr log-U[1e-4, 3e-3] | lr log-U[1e-4, 3e-3] | `max_depth` {None,16,32,64} | lr log-U[1e-4,3e-3] | lr log-U[1e-4,3e-3] |
| **3. Dropout / feature fraction** | dropout {0.0,0.1,0.2,0.3} | dropout {0.0,0.1,0.2,0.3} | dropout {0.0,0.1,0.2,0.3,0.5} | `max_features` {sqrt, log2, 0.1, 0.3} | dropout {0.0,0.1,0.2,0.3,0.5} | dropout {0.0,0.1,0.2,0.3,0.5} |
| **4. Training length / granularity** | filter width {4,6,8} | n GIN layers {2,3,5} | n layers {2,3,4} | `min_samples_leaf` {1,2,5,10} | n layers {2,3,4} | n layers {1,2,3} |

Fixed (not tuned) and identical where applicable: batch size 256, Adam, max epochs 150, early stopping patience 15 on validation MSE, bf16 AMP, truncation lengths per § 3(c), ECFP4 = Morgan r 2 / 2048 bits.

Published hyperparameters from the original papers sit **inside** these ranges (DeepDTA's 32/64/96 filter progression; GraphDTA's GIN depth; cf. the DeepGS-reported DeepDTA input dimensions), so we are not handicapping the deep models by searching the wrong neighbourhood — a point to state explicitly.

---

## 7. Statistical comparison

### 7.1 Primary inference — grouped (cluster) bootstrap of the paired difference

Pointwise squared errors are **not independent**: test pairs share drugs and targets, which is exactly the dependence structure the cold regimes are built around. A plain Wilcoxon over ~6,000 test pairs would be anti-conservative and a reviewer of an evaluation-integrity paper will say so.

Protocol, for each (dataset × regime) and each planned model pair (A, B):

1. Pool the per-pair predictions of A and B across the 5 folds (folds are identical, so the pairing is exact).
2. Define the **resampling unit** = the regime's grouping unit: **pairs** for random, **drugs** for cold-drug, **targets** for cold-target.
3. Draw 10,000 bootstrap resamples **of units** with replacement, keeping all pairs belonging to a drawn unit.
4. For each resample compute `Δ = metric(A) − metric(B)` (for MSE, CI, Pearson, Spearman separately).
5. Report the observed `Δ`, the **BCa 95 % confidence interval**, and the bootstrap two-sided p-value.

Pre-registered direction: two-sided throughout. No directional hypothesis is tested one-sided after seeing the data.

### 7.2 Secondary — fold-level paired tests

- **Wilcoxon signed-rank** on the 5 paired fold-level metric values, exact p, **with the n = 5 floor of 0.0625 stated in the caption**. Reported as corroboration only.
- When comparing **all six settings at once** within a (dataset × regime) cell: **Friedman test over the 5 folds × 6 settings**, followed by **Nemenyi** post-hoc with a critical-difference diagram. Six settings and five blocks is low power; it is reported as a descriptive ranking aid, labelled as such.
- Pooling the two datasets (10 fold-level observations) is reported as a sensitivity analysis only, since Davis and KIBA are different label scales.

### 7.3 Multiplicity

The comparison family is **declared before any run**:

- per (dataset × regime) cell: M1/M2/M3 each vs C1 (3 tests) + each model vs its matched single-view control (3 tests) = **6 primary tests per cell**;
- 2 datasets × 3 regimes = 6 cells → **36 primary tests**.

**Holm–Bonferroni within each cell** (6 tests per family) is the primary correction; a Benjamini–Hochberg FDR over all 36 is reported alongside as the more liberal view. Both are shown; neither is chosen after the fact.

### 7.4 Effect size (no p-value stands alone)

| Quantity | Definition |
|---|---|
| Absolute degradation | `Δ_MSE = MSE(regime) − MSE(random)`, same setting, same dataset |
| Relative retention | `R_CI = (CI_regime − 0.5) / (CI_random − 0.5)` — "what fraction of the achieved ranking skill above chance survives"; CI's chance level is 0.5, so this is the natural normalisation and the paper's headline number |
| Control gap | `G = MSE(model) − MSE(best single-view control)` in the same cell; `G ≥ 0` means the model is not beating a shortcut |
| Cliff's δ | on the per-pair squared-error differences between two settings (non-parametric, no distributional assumption) |
| Cohen's d | on fold-level means, for comparability with #39 which reports `d = 1.31` and `d = 4.56` |

### 7.5 RQ5 — rank stability

Within each dataset, rank the 6 settings by mean MSE under each regime, then compute **Kendall τ** between regime pairs (random↔cold-drug, random↔cold-target, cold-drug↔cold-target) and count pairwise reversals. This is the direct Davis/KIBA analogue of #57's τ analysis, with bootstrap CIs on τ obtained from § 7.1's resamples. τ over 6 items is coarse; the reversal *count* is reported alongside, as #57 does.

---

## 8. Ablation and the minimum additional analysis a reviewer will demand

### 8.1 The ablation / control table

| Row | Setting | What is removed / changed | What the row proves |
|---|---|---|---|
| A0 | M1 / M2 / M3, random | — (reference) | the optimistic regime; calibration against the literature |
| A1 | M1 / M2 / M3, cold-drug and cold-target | drug (resp. target) identity is unseen | RQ1: magnitude of the collapse |
| A2 | C2 ligand-only | the **entire target view** | if ligand-only ≈ full model, the model never used the protein. Atas Guvenilir & Doğan found their best model under a fully-dissimilar split was *"quite close to the only-ecfp4 model"* — the exact outcome this row is designed to detect |
| A3 | C3 target-only | the **entire drug view** | the complementary shortcut; on Davis (complete matrix, 442 targets) target-only has real predictive mass |
| A4 | C1 RF-ECFP4 (and C1b if approved) | deep learning itself | RQ2: does a shallow model close the gap, as #39 reports |
| A5 | **C1-ctrl / C2-ctrl: matched-size, matched-diversity random control** | *nothing is removed* — the split is changed, see § 8.2 | **RQ4: isolates entity novelty from training-set size and diversity.** Without this row the whole paper is confounded |
| A6 | Davis, non-censored test subset (`pKd > 5`) | the censored non-binder mass | 20,931/30,056 Davis pairs sit at pKd = 5; a model can win on MSE by predicting the mode. This row shows whether the ranking of models is an artefact of the censored mass |
| A7 | per-held-out-entity error distribution, cold regimes | — (re-analysis of A1's saved predictions, free) | is the collapse uniform, or driven by a handful of outlier drugs/targets? (#56: "severe target-dependent variability") |

Rows A6 and A7 require **no new training** — both are re-analyses of the saved per-pair predictions (§ 9.3). That is why predictions are persisted.

### 8.2 The confound control, in detail (this is the most important part of the design)

**The wrong inference we must prevent.** Suppose M2 scores MSE 0.25 on random and 0.55 on cold-drug. A reader may conclude "the model cannot generalise to unseen drugs". But a cold-drug training set differs from a random training set in **three** ways at once: (i) test drugs are unseen, (ii) the number of training pairs may differ, (iii) the number of *distinct* training drugs is smaller (chemical diversity drops). Only (i) is the phenomenon of interest.

**How much of the confound is already structurally absent.** On **Davis the matrix is complete**, so a cold-drug training set and a random training set of the same nominal fraction contain **the same number of pairs**. Cause (ii) therefore does not apply to Davis. Cause (iii) does: distinct training drugs drop from 68 to ≈ 48 (train only, after the validation carve-out). On **KIBA (24.5 % dense)** both (ii) and (iii) apply.

**The control that isolates (i).** For every cold-drug fold `k`, build a *random* split that is matched to it:

```
C1-ctrl(k):  take D_tr(k) = the exact training drug set of cold-drug fold k
             restrict the data to pairs whose drug ∈ D_tr(k)
             hold out a RANDOM 20 % of those pairs as the test set
             (so test drugs ARE seen in training — the only difference from fold k)
```

By construction `C1-ctrl(k)` has (a) the same number of distinct training drugs, (b) the same target coverage, and (c) a training-pair count matched to fold `k`'s (exactly on Davis; matched to within ±2 % on KIBA by subsampling the larger side down to the smaller — the subsample seed is recorded).

Then:

```
total gap     = MSE(cold-drug k)      − MSE(random full)
novelty gap   = MSE(cold-drug k)      − MSE(C1-ctrl k)        ← attributable to drug novelty alone
diversity gap = MSE(C1-ctrl k)        − MSE(random full)      ← attributable to lost pairs/diversity
```

and the two components sum to the total gap by construction. `C2-ctrl(k)` is the exact analogue for cold-target. **If the novelty gap is small and the diversity gap large, the "cold-start collapse" headline is wrong and we must say so.** That is precisely why this control is non-negotiable.

Scale: run A5 for **4 settings (M1, M2, M3, C1) × 2 datasets × 2 controls × 3 folds = 48 runs** (3 folds, not 5, to stay inside the GPU cap — § 9).

### 8.3 Free analytic references (zero GPU, flagged as a scope addition)

Two reference points cost nothing and pre-empt obvious reviewer questions:

- **Constant predictor** (`ŷ = mean(y_train)`): the MSE floor. On Davis, with 70 % of labels at pKd = 5, this floor is low and must be printed next to every model's MSE, otherwise the MSE column is uninterpretable.
- **Nearest-neighbour copy baseline**: `ŷ(d,t) = y(d*, t)` where `d*` is the training drug with the highest ECFP4 Tanimoto to `d` (and the symmetric version for cold-target). #52 (Ong et al. 2023) showed a nearest-neighbour copy **matches** a DeepDTA-class CNN under per-inhibitor folds. If that reproduces here it is the single most quotable result in the paper.

Both are deterministic, CPU-only, seconds to compute. **Both are additions to the locked scope and need approval** (§ 13, item 3).

### 8.4 Interpretation protocol, written down in advance

| Observed pattern | Permitted conclusion | Required qualifier |
|---|---|---|
| Deep collapses, RF holds, **novelty gap large**, equal budget verified, ligand-only well below the full model | Deep inductive bias does not transfer to unseen entities on these benchmarks; a fingerprint-based shallow model is the more robust choice at this data scale | Two kinase-centric benchmarks only; 68 drugs on Davis; no claim about larger/chemically broader data |
| Deep collapses, RF holds, but **diversity gap dominates** | The effect is training-set size/diversity, **not** novelty. Headline must be reworded | report both components explicitly |
| Deep collapses and **ligand-only ≈ full model under random** | The random-split advantage was a drug-identity shortcut, not interaction modelling | cite #53, #55, Atas Guvenilir & Doğan |
| Everything collapses, including RF and both controls | The cold task may be near-unlearnable at this scale | must report the constant-predictor floor and the NN-copy reference, or the result is uninterpretable |
| Deep does **not** collapse | Report it. A negative result against our own expectation is the most valuable outcome here | check for a split bug before believing it (§ 4.1 assertions) |

---

## 9. Runs, resources and time

### 9.1 Per-run cost estimates on the available hardware

RTX 4070 (12 GB, bf16/fp16 AMP, measured 19.6 TFLOPS FP32 / 61.2 TFLOPS FP16), i5-14400F (10 C / 16 T), 16 GB RAM. All neural settings: batch 256, max 150 epochs, early stopping patience 15, bf16 AMP, `cudnn.benchmark = True`, pre-encoded tensors held in RAM, `num_workers = 4`, `persistent_workers = True`.

| Setting | Davis / run | KIBA / run | Device | VRAM (est.) |
|---|---|---|---|---|
| M1 DeepDTA | **4 min** | **15 min** | GPU | < 1.5 GB |
| M2 GraphDTA (GIN) | **6 min** | **18 min** (graphs for the 2,111 molecules cached once; custom collate from an index) | GPU | < 2.5 GB |
| M3 MLP ECFP4+AAC | **1 min** | **3 min** | GPU | < 1 GB |
| C2 ligand-only | **1 min** | **3 min** | GPU | < 1 GB |
| C3 target-only | **1 min** | **3 min** | GPU | < 0.5 GB |
| C1 RF-ECFP4 | **3 min** | **30 min** | **CPU (runs concurrently with GPU work)** | — |

All comfortably under the locked 4 GB VRAM ceiling.

### 9.2 Full experiment table

**Main grid — 6 settings × 2 datasets × 3 regimes × 5 folds = 180 runs.**

| Dataset | Setting | runs | min/run | subtotal |
|---|---|---|---|---|
| Davis | M1 | 15 | 4 | 60 min |
| Davis | M2 | 15 | 6 | 90 min |
| Davis | M3 | 15 | 1 | 15 min |
| Davis | C2 | 15 | 1 | 15 min |
| Davis | C3 | 15 | 1 | 15 min |
| Davis | C1 | 15 | 3 | *45 min CPU* |
| KIBA | M1 | 15 | 15 | 225 min |
| KIBA | M2 | 15 | 18 | 270 min |
| KIBA | M3 | 15 | 3 | 45 min |
| KIBA | C2 | 15 | 3 | 45 min |
| KIBA | C3 | 15 | 3 | 45 min |
| KIBA | C1 | 15 | 30 | *450 min CPU* |
| **Main grid GPU** | | **150 GPU runs** | | **825 min ≈ 13.8 h** |
| **Main grid CPU** | | 30 RF runs | | 495 min ≈ 8.3 h (concurrent) |

**HPO — 6 settings × 2 datasets × 3 regimes × 12 trials = 432 trials.** Trials at 25 % epochs; KIBA trials on a 40 % training subsample.

| Dataset | Setting | trials | min/trial | subtotal |
|---|---|---|---|---|
| Davis | M1 | 36 | 1.2 | 43 min |
| Davis | M2 | 36 | 1.8 | 65 min |
| Davis | M3 / C2 / C3 | 108 | 0.3 | 32 min |
| Davis | C1 | 36 | 0.9 | *32 min CPU* |
| KIBA | M1 | 36 | 1.8 | 65 min |
| KIBA | M2 | 36 | 2.2 | 79 min |
| KIBA | M3 / C2 / C3 | 108 | 0.4 | 43 min |
| KIBA | C1 | 36 | 12 | *432 min CPU* |
| **HPO GPU** | | | | **327 min ≈ 5.5 h** |
| **HPO CPU** | | | | 464 min ≈ 7.7 h (concurrent) |

**A5 confound controls — 4 settings × 2 datasets × 2 controls × 3 folds = 48 runs.**

| Dataset | Setting | runs | min/run | subtotal |
|---|---|---|---|---|
| Davis | M1 / M2 / M3 | 6 / 6 / 6 | 4 / 6 / 1 | 24 + 36 + 6 = 66 min |
| Davis | C1 | 6 | 3 | *18 min CPU* |
| KIBA | M1 / M2 / M3 | 6 / 6 / 6 | 15 / 18 / 3 | 90 + 108 + 18 = 216 min |
| KIBA | C1 | 6 | 30 | *180 min CPU* |
| **A5 GPU** | | **36 GPU runs** | | **282 min ≈ 4.7 h** |

**R6 calibration replication (§ 10) — M1 and M2 on the DeepDTA repository's own published 6-fold split, 1 run each, 2 datasets = 4 runs ≈ 43 min GPU.**

| Block | GPU runs | GPU hours |
|---|---|---|
| Main grid | 150 | 13.8 |
| HPO | (432 trials) | 5.5 |
| A5 confound controls | 36 | 4.7 |
| R6 calibration | 4 | 0.7 |
| **Total** | **190 GPU runs + 432 HPO trials** | **≈ 24.7 GPU hours** |
| RF (CPU, concurrent) | 42 runs + 72 trials | ≈ 16 CPU hours |

### 9.3 Trimming already applied to stay under the 25 GPU-hour ceiling

Stated explicitly, because every trim is a limitation to disclose:

1. **HPO trials cut from 20 to `B = 12` per cell** (−≈ 3.7 h). Still equal across all settings, so the equal-budget guarantee holds; the absolute search is shallower, and that is a stated limitation.
2. **KIBA HPO trials run on a 40 % training subsample** (−≈ 3 h), identical subsample for all settings.
3. **A5 confound controls at 3 folds instead of 5, and for 4 of 6 settings** (−≈ 3.5 h). The single-view controls C2/C3 do not get A5; their novelty/diversity decomposition is left to the full paper.
4. **GraphDTA on KIBA requires the molecular-graph cache and custom collate** to reach 18 min/run. Without that engineering it is ≈ 25 min/run and the total exceeds the cap by ≈ 1.8 h; the cache is therefore a **hard requirement**, not an optimisation.
5. **No ensembling, no 10-fold, no multi-seed-per-fold.** The optional 3-extra-seeds footnote (§ 4.3) is not in the budget.

### 9.4 Discrepancy with the locked budget — flagged, not silently absorbed

`profile.md` locks "≈ 90 runs × 10–15 min ≈ 15–20 GPU hours". The arithmetic behind 90 is **6 settings × 3 regimes × 5 repeats = 90 — which covers one dataset.** With both Davis and KIBA the main grid is necessarily **180** runs (150 on GPU, 30 on CPU). The *hour* estimate in the locked scope was close to right (main grid = 13.8 GPU h, inside the 15–20 h band); only the run count was under-stated, because RF, ligand-only and target-only runs are minutes each.

Total including HPO and the A5 controls is **≈ 24.7 GPU hours** — above the locked 15–20 h band and just inside the 25 h instruction ceiling. Options are put to the researcher in § 13 item 5.

### 9.5 Wall clock and environment

- 24.7 GPU hours + 16 concurrent CPU hours → **4–5 calendar days at ~6 h/day of unattended batch time**, with the RF jobs scheduled alongside GPU jobs.
- **No free/cloud GPU is needed.** Everything fits in < 2.5 GB VRAM on the local 4070. Colab/Kaggle are reserved for risk R1 only.
- Downloads: **< 50 MB total**, i.e. < 5 minutes even at ~0.2 MB/s. No download warning threshold is approached.
- RAM: the KIBA ECFP4+AAC matrix is ≈ 118k × 2,068 float32 ≈ 0.98 GB; held as `uint8` fingerprints (0.24 GB) and expanded per batch on the GPU. The KIBA RF is the only real RAM pressure point (risk R4).

### 9.6 Run directory layout and reproducibility

```
experiment/runs/<run-id>/
  config.json        resolved hyperparameters; manifest path + SHA-256; git commit hash; seed; regime; fold
  env.json           python, torch, cuda, cudnn, PyG, RDKit, sklearn, numpy versions; GPU name; driver
  metrics.json       MSE, RMSE, MAE, CI, Kendall τ-b, Pearson, Spearman, r_m²; plus per-target and per-drug breakdowns
  predictions.parquet  (pair_id, drug_id, target_id, y, ŷ, is_censored)   ← enables A6, A7 and § 7.1 without retraining
  train_log.csv      per-epoch train / val loss, lr, wall time
  stdout.log
  ci_validation.json assertion that the O(n log n) CI equals the O(n²) reference on a 2,000-pair subsample
  best.pt            ONLY for fold 1 of each (dataset × regime × setting); other folds are checkpoint-free to save disk
```

- `run-id = {dataset}_{regime}_f{fold}_{setting}_{YYYYMMDDHHMMSS}_{git7}`
- **Seeds:** `seed = 1000 * fold + setting_index`, set for `random`, `numpy`, `torch`, `torch.cuda`, and the DataLoader generator. Recorded in `config.json`.
- **Determinism, stated honestly:** `cudnn.benchmark = True` is kept for speed, so GPU reductions are not bit-wise reproducible. **Splits, folds, feature encodings and the RF are exactly reproducible; neural runs are reproducible to within fold-level noise.** The paper will say this rather than claim bit-wise determinism.
- **Git:** `experiment/` is a Git repository. The runner refuses to start if `git status --porcelain` is non-empty (override `--allow-dirty` for debugging only, which stamps `"dirty": true` into `config.json`). The commit hash is in the run-id and in `config.json`.
- **Single aggregation point:** one script globs `runs/*/metrics.json` → `results/all_runs.parquet` → `results/main_table.csv`, `results/stats.csv`, `results/figures/*`. **Every number that reaches the manuscript carries its run-id**, satisfying system rule 2 and the checklist item "every number auto-generated from run outputs".

---

## 10. Risks and fallbacks

| # | Risk | Trigger | Fallback |
|---|---|---|---|
| **R1** | **GraphDTA on KIBA exceeds 16 GB RAM** | OOM or thrashing during KIBA GIN training | (a) cache the 2,111 PyG `Data` objects once in a dict and index by pair with a custom collate — graphs are tiny, the cost is object churn, not size; (b) `num_workers = 2`, `persistent_workers = True`, `pin_memory = False`; (c) keep protein tokens as `int8`; (d) if still failing, move **only** the KIBA GraphDTA cells to Kaggle (16 GB VRAM, 30 GB RAM) via `notebooks/run_colab.ipynb` and record the different hardware in `env.json` — a documented hardware split is acceptable; an unrecorded one is not |
| **R2** | **Download fails or stalls** (internet ~0.2 MB/s) | retrieval of the DeepDTA release fails | Both datasets are < 50 MB, so this is a connectivity rather than a bandwidth risk. Order of fallbacks: DeepDTA GitHub release → TDC (`tdc.multi_pred.DTI`) → the original supplementary data of Davis et al. 2011 and Tang et al. 2014. **Whatever is used, record the source URL + SHA-256 in the data card and re-run § 2.4 V1/V2 — any version mismatch invalidates comparability to the published numbers** |
| **R3** | **Our CI differs from the originals' CI** by convention | our replicated random-split CI diverges from the literature values in § 11 by more than ~0.01 at matching MSE | (a) the definition and its tie policy are pinned and printed in the Methods (§ 1.3); (b) Kendall τ-b is reported alongside as a convention-free ranking metric; (c) R6's calibration run on the published 6-fold split localises whether the divergence is the metric or the model; (d) if an alternative convention (tied labels counted in `Z`) reproduces the published value, report **both** CI variants in a supplementary column rather than switching silently |
| **R4** | **KIBA RF too slow or RAM-hungry** | > 45 min/run or memory pressure | `uint8` fingerprints; `n_jobs = 5` (not 10, to leave cores for the GPU feeder); cap `n_estimators ≤ 300` on KIBA (already reflected in § 6's space); `max_features = 'sqrt'`. If still infeasible, substituting `ExtraTreesRegressor` or `HistGradientBoostingRegressor` would **deviate from the locked scope** and requires approval (§ 13 item 6) |
| **R5** | **Davis cold-drug variance is still huge** with 5 folds of ~14 drugs | fold-level SD comparable to the mean effect | Report **all five fold values individually**, never mean ± SD alone. Primary inference is the drug-level grouped bootstrap (§ 7.1), which handles this correctly. Escalation if the researcher approves: `GroupKFold(10)` on Davis cold-drug for M1/M2/C1 only (+ ≈ 1.2 GPU h) |
| **R6** | **Our re-implementations are simply weaker than the originals**, making any "collapse" claim unsafe | our random-split MSE is far from § 11's reference values | Pre-planned **calibration replication**: train M1 and M2 once per dataset on the DeepDTA release's **own published 6-fold split** (4 runs, ≈ 43 min) and print the result beside the literature numbers. If we land in the right regime, the collapse claims rest on a credible implementation; if we do not, we report the gap honestly before interpreting anything else. **This table goes in the paper, not just in the supplement** |
| **R7** | **A split bug produces a suspiciously good cold-start result** | cold-start ≈ random for some setting | The § 4.1 assertions run before training and abort on violation; additionally the § 5.3 similarity distributions are inspected — a cold split whose test-drug NN-Tanimoto distribution looks like the random split's is a bug, not a finding |
| **R8** | **`experiment-auditor` rejects the pipeline** after the runs | audit finds leakage or an evaluation error | Mitigated structurally: splits are on-disk artefacts with checksums (§ 4.4), the operation order is fixed (§ 5.1), predictions are persisted so most re-analyses need no retraining (§ 9.6). A re-run of the full grid would cost ≈ 14 GPU h — budget one contingency re-run in the schedule |

---

## 11. Reference numbers from the literature (random split, Davis / KIBA)

### 11.1 Retrieved verbatim — usable as reference, with the caveat in § 11.3

**Davis, random/standard split** — source: Lin et al. 2020 (DeepGS, `10.3233/faia200232`, arXiv:2003.13902), Table "CI-Davis", retrieved via Lacuna `get_paper(art_f93a046ef0454e898c0ccbd900843224, view="fulltext")`. The table's own caption states: *"The results of KronRLS, SimBoost and DeepDTA are reported from [Öztürk et al. 2018]"*.

| Method | CI ↑ | MSE ↓ | r_m² ↑ | AUPR ↑ |
|---|---|---|---|---|
| KronRLS | 0.871 | 0.379 | 0.407 | 0.661 |
| SimBoost | 0.872 | 0.282 | 0.644 | 0.709 |
| DeepCPI | 0.867 | 0.293 | 0.607 | 0.705 |
| **DeepDTA** | **0.878** | **0.261** | **0.630** | **0.714** |
| DeepGS | 0.882 | 0.252 | 0.686 | 0.763 |

**KIBA, random/standard split** — same source, Table "CI-KIBA", same attribution.

| Method | CI ↑ | MSE ↓ | r_m² ↑ | AUPR ↑ |
|---|---|---|---|---|
| KronRLS | 0.782 | 0.411 | 0.342 | 0.635 |
| SimBoost | 0.836 | 0.222 | 0.629 | 0.760 |
| DeepCPI | 0.852 | 0.211 | 0.657 | 0.782 |
| **DeepDTA** | **0.863** | **0.194** | **0.673** | **0.788** |
| DeepGS | 0.860 | 0.193 | 0.684 | 0.801 |

**GraphDTA, Davis** — source: HiF-DTA (arXiv:2510.27281), Table 3, retrieved via Lacuna `get_paper(art_2b7c1384378a4e71bbec6ca1a8893f7a, view="fulltext")`. Third-party reported, 5-fold CV protocol.

| Method | CI ↑ | r_m² ↑ | PCC ↑ | MSE ↓ |
|---|---|---|---|---|
| **GraphDTA** | **0.888** | **0.699** | **0.8475** | **0.232** |
| AttentionDTA | 0.8947 | 0.7404 | 0.8721 | 0.1912 |
| ColdDTA | 0.8938 | 0.7606 | 0.8861 | 0.1695 |
| PSICHIC | 0.884 | 0.7262 | 0.8802 | 0.1783 |
| HiF-DTA | 0.9026 | 0.762 | 0.8921 | 0.1654 |

**KIBA, same source, Table 5** (for context on the current frontier): AttentionDTA CI 0.8799 / MSE 0.1668; ColdDTA CI 0.8689 / MSE 0.1762; AttentionMGT-DTA CI 0.893 / MSE 0.14; PSICHIC CI 0.8816 / MSE 0.1556; HiF-DTA CI 0.8948 / MSE 0.1387. **The table contains no GraphDTA row for KIBA.**

**From `literature.md` § 4a (abstract-level, re-verify before citing a number):** Bidgoli, Mahdavi & Malek 2026 (`10.1186/s13321-025-01146-6`) — Davis MSE 0.182 / CI 0.915; KIBA MSE 0.135 / CI 0.902. The strongest random-split DTA figures in the survey.

### 11.2 `not retrieved` — must be read from the source tables, must never be guessed

| Quantity | Status |
|---|---|
| **GraphDTA on KIBA** (MSE, CI) | **not retrieved** — absent from the HiF-DTA comparison table; must be read from Nguyen et al. 2020 (`10.1093/bioinformatics/btaa921`) Table 2 |
| **DeepDTA / GraphDTA under cold-drug or cold-target on Davis/KIBA** (MSE, CI) | **not retrieved.** #16 (Nguyen et al. 2022, `10.1093/bib/bbac269`) defines and reports these regimes, but no numbers appeared in retrieved text. #39 reports Davis cold-drug/cold-target as **median AUC** on a *cleaned* 25,772-pair Davis with LOO folds, which is neither our metric nor our split |
| **RF-ECFP4, ligand-only, target-only on standard Davis/KIBA affinity regression** | **not retrieved.** Atas Guvenilir & Doğan (2023) report `only-ecfp4` Spearman 0.302 / 0.379 / 0.709 (fully-dissimilar / dissimilar-compound / random) and `random200` 0.193 / 0.436 / 0.861 — but on **ChEMBL protein-family datasets and mDavis**, not standard Davis/KIBA (verified in full text, `contested-refs.md` § ب.2). Their numbers are a qualitative expectation, **not** a baseline for our table |
| MolTrans, DrugBAN, TransformerCPI, HyperAttentionDTI, DataDTA on Davis/KIBA | **not retrieved** (`literature.md` § 4a already flags this). Out of scope here anyway |

### 11.3 How these numbers may and may not be used

1. They are **context, not a leaderboard we enter.** Every number above comes from a *different* split (DeepDTA's own 6-fold protocol, or HiF-DTA's 5-fold CV), different tuning and different implementations. Our random-split numbers will not be directly comparable.
2. Three of the five Davis/KIBA rows are **third-party restatements** ("reported from Öztürk et al. 2018"). Before submission, `citation-verifier` must read **Öztürk et al. 2018 Table 2/3 and Nguyen et al. 2020 Table 2 directly** and either confirm or correct every value used. `profile.md` already carries this caveat: *"Baseline numbers for GraphDTA … were not available in retrieved abstracts; any number used must be read from the papers' own tables."*
3. Only the **R6 calibration run** (§ 10) produces a figure that is legitimately comparable to these, because it uses the publishers' own split files.

### 11.4 Transparency: why Lacuna's benchmark endpoint supplied nothing

`search_benchmarks(query="Davis KIBA drug target affinity")` returned **0 results**; `search_benchmarks(query="Davis")` returned 28 benchmarks, **all of which are the video-object-segmentation DAVIS family** (DAVIS 2016/2017, Ref-DAVIS17, TAP-Vid-DAVIS, …). Lacuna's curated benchmark graph contains **no Davis/KIBA drug–target-affinity cohort**, so `get_benchmark_results` could not be used and no evidence-backed cohort of Davis/KIBA DTA scores exists there. `get_paper("10.1093/bioinformatics/bty593")` also returned `found: false` — the DeepDTA paper itself is outside Lacuna's indexed corpus. Every reference number in § 11.1 was therefore obtained by reading **full text of indexed ML/AI papers that tabulate those baselines** (`get_paper(view="fulltext")`), which is why they are third-party restatements and why § 11.3 item 2 is mandatory.

---

## 12. Implementation plan — ordered hand-offs

| # | Owner | Deliverable | Gate before proceeding |
|---|---|---|---|
| 1 | `dataset-curator` | Davis + KIBA in `D:\ResearchSystem\datasets\davis-kiba\`; `experiment/data/selection.md`; `experiment/data/data-card.md` with SHA-256s, license, and written answers to V1–V5 (§ 2.4) | V1 and V2 pass, or the deviation is documented and accepted |
| 2 | `ml-engineer` | `src/splits.py` → the 10 manifests of § 4.4 + `*.audit.json`; `MANIFEST.sha256` | all § 4.1 assertions pass; KIBA achieved pair fractions within ±2 pp |
| 3 | `ml-engineer` | `src/leakage_descriptive.py` → § 5.3 Tanimoto and sequence-identity distributions; 3 figure panels; `results/leakage_descriptive.csv` | sanity: random-split NN-similarity must be visibly **higher** than cold-split; if not, step 2 has a bug |
| 4 | `ml-engineer` | `src/features.py` (ECFP4, AAC, char encoders, graph cache), `src/metrics.py` (§ 1 incl. the O(n²) CI validator), `src/runner.py` (run dir, env capture, git gate) | `metrics.py` unit-tested against hand-computed CI/Pearson/Spearman on a 10-point toy set |
| 5 | `ml-engineer` | **Cheap settings first:** M3, C1, C2, C3 across all cells (60 GPU runs + 30 CPU runs, ≈ 3.5 GPU h) | end-to-end pipeline validated on cheap runs before any expensive run |
| 6 | `ml-engineer` | HPO, all 72 cells, `B = 12` (§ 6) → `runs/hpo/*/study.db` + `results/hpo_selected.json` | 12 completed trials per cell; no cell silently short |
| 7 | `ml-engineer` | Main grid, **Davis** (M1, M2 added): 30 GPU runs, ≈ 2.5 h | per-fold metrics written; no manifest-hash mismatch |
| 8 | `ml-engineer` | Main grid, **KIBA** (M1, M2): 30 GPU runs, ≈ 8.3 h | R1 watch: RAM headroom logged each run |
| 9 | `ml-engineer` | **A5 confound controls** (§ 8.2): 36 GPU + 6 CPU runs, ≈ 4.7 h | novelty/diversity decomposition sums to the total gap per fold (identity check) |
| 10 | `ml-engineer` | **R6 calibration replication** on the published 6-fold split: 4 runs, ≈ 0.7 h | result printed next to § 11.1 |
| 11 | `ml-engineer` | `src/aggregate.py` → `results/all_runs.parquet`, `main_table.csv`; `src/stats.py` → grouped bootstrap, Holm/BH, effect sizes, Friedman/Nemenyi, RQ5 τ table; A6/A7 re-analyses from saved predictions | every manuscript cell traceable to a run-id |
| 12 | `experiment-auditor` | audit report: leakage, split integrity, metric correctness, budget parity, statistics | **no results chapter is written before this clears** (system rule 3) |
| 13 | `results-analyst` → `academic-writer` | tables + the 3 locked figures (performance collapse; convergence curves; similarity distributions) and the Results/Discussion text | — |

**Figures (locked at 3 by `profile.md`, with the panel content specified here):**
1. *Performance collapse* — MSE and CI per setting across the three regimes, both datasets, individual fold points overlaid on the mean, with the constant-predictor floor as a reference line.
2. *Convergence curves* — validation MSE vs epoch for M1/M2/M3 under each regime (from `train_log.csv`), showing whether cold-start failure is underfitting or overfitting.
3. *Similarity distributions* — § 5.3 Tanimoto and sequence-identity ECDFs per regime.
The A5 decomposition is best shown as a fourth panel; if the 3-figure limit holds, it becomes the main table's bottom block.

---

## 13. القرارات التي تحتاج موافقة الباحث

> كل بند أدناه خيار حقيقي لا يستطيع الوكيل حسمه نيابةً عنك، ولكل واحد توصية وسببها. البنود 1 و 2 و 5 تحجب بدء التنفيذ.

1. **k-fold على مستوى الكيان بدل تقسيم واحد × 5 بذور.**
   **الموصى به: نعم — `GroupKFold(5)` للتقسيمين الباردين و `KFold(5)` للعشوائي، ببذرة واحدة لكل fold.**
   السبب: Davis فيه **68 دواءً فقط**؛ تقسيم واحد يضع ~14 دواءً في الاختبار، و«5 بذور» على تقسيم ثابت تقيس ضجيج التهيئة لا تباين التقسيم — أي أنها تُنتج ± انحرافاً ضيقاً ومُضلّلاً. عدد التشغيلات **لا يتغير** (5 تدريبات كما هي)، وكل دواء يُختبر مرة واحدة بالضبط، والـ folds متطابقة بين النماذج الستة فيصير كل مقارنة مزدوجة تماماً. الثمن: لا نقيس تباين التهيئة (يمكن إضافة 3 بذور لـ M1/M2 على fold 1 فقط بـ ~50 دقيقة كحاشية).

2. **ميزانية الضبط: `B = 12` تجربة Optuna لكل (داتا سيت × تقسيم × إعداد)، 72 خلية، 432 تجربة.**
   **الموصى به: نعم، 12.**
   السبب: 20 تجربة كانت تكلّف ~3.7 ساعة GPU إضافية وتدفعنا فوق سقف 25 ساعة. الشرط الحاسم ليس «كم تجربة» بل **التساوي**: 12 لكل إعداد، أربعة معاملات فائقة لكل إعداد من نفس الفئات المنطقية الأربع (§ 6). بغير التساوي ينهار أي استنتاج عن «العميق لا يتفوق». إن أردت 20 فالحل الوحيد هو حذف شيء آخر (الأرجح: تقليص A5 إلى داتا سيت واحد).

3. **إضافتان مجانيتان خارج النطاق المُقفل: المتنبئ الثابت و nearest-neighbour copy** (§ 8.3).
   **الموصى به: نعم لكليهما — صفر ساعة GPU، CPU بثوانٍ.**
   السبب: في Davis **20,931 من 30,056 زوجاً عند pKd = 5**؛ بغير أرضية المتنبئ الثابت لا يمكن قراءة عمود MSE إطلاقاً، وأول محكّم سيسأل عنها. و#52 أثبت أن ناسخ أقرب جار **يعادل** شبكة من صنف DeepDTA تحت folds على مستوى الـ inhibitor — إن تكرّر ذلك عندنا فهو أقوى نتيجة في البحث.

4. **ضابط Random Forest: هل نضيف `C1b = RF(ECFP4 ‖ AAC)` إلى جانب `C1a = RF(ECFP4)` المنصوص عليه؟**
   **الموصى به: نعم، أضف C1b.**
   السبب: `RF(ECFP4)` وحده **لا يرى الهدف إطلاقاً**، فهو معلوماتياً مطابق لضابط ligand-only ولا يصلح جواباً على «هل RF يقفل الفرق» تحت cold-target. C1b هو النظير المُطابق معلوماتياً لـ M3 وهو الذي يُجيب فعلاً على سؤال البحث. RF يعمل على CPU بالتوازي → **صفر ساعة GPU إضافية** (+~8 ساعات CPU متوازية).

5. **تجاوز الميزانية: التقدير الكلي ≈ 24.7 ساعة GPU مقابل 15–20 المُقفلة** (§ 9.2, § 9.4).
   **الموصى به: اعتماد 24.7 ساعة كما هي.**
   السبب: الشبكة الرئيسية وحدها 13.8 ساعة — **داخل** النطاق المُقفل. الزيادة كلها من الضبط (5.5) وضوابط التشويش A5 (4.7) وفحص المعايرة R6 (0.7)، وهي الثلاثة التي تجعل البحث قابلاً للنشر. وانتبه: الرقم «90 تشغيلاً» في `profile.md` حسابه 6 إعدادات × 3 تقسيمات × 5 تكرارات = 90 **لداتا سيت واحد**؛ مع Davis و KIBA يصير 180 بالضرورة (150 منها GPU). الخيار البديل إن أردت الالتزام بـ 20 ساعة: حذف A5 من KIBA (−3.9 ساعة) — **لا أنصح به**، لأن A5 هو الضابط الذي يمنع التفسير الخاطئ للنتيجة الأساسية.

6. **بديل RF على KIBA إن تعذّر** (`ExtraTrees` أو `HistGradientBoosting` بدل `RandomForest`).
   **الموصى به: موافقة مشروطة مسبقاً — يُستخدم فقط إذا فشل RF فعلياً، ويُذكر صريحاً في البحث.**
   السبب: KIBA بـ 95 ألف صف × 2048 بت مع RAM 16 GB نقطة ضغط حقيقية (R4). طلب الموافقة الآن يوفّر دورة انتظار في منتصف التنفيذ. سنجرّب أولاً `uint8` + `n_jobs=5` + `n_estimators ≤ 300`.

7. **هل نُبقي ضابط target-only على KIBA؟**
   **الموصى به: نعم، أبقِه.**
   السبب: كلفته 3 دقائق للتشغيل (15 تشغيلاً = 45 دقيقة إجمالاً) — لا شيء تقريباً. وهو الضابط الذي يكشف اختصار «هوية الهدف»، وKIBA فيه 229 هدفاً فقط مقابل 2,111 دواءً، أي أن هوية الهدف فيه **كثيفة جداً** وقدرة target-only فيه متوقَّعة أن تكون عالية — وهذه بحد ذاتها نتيجة تستحق النشر.

8. **ثلاث نقاط بيانات تحتاج قراراً من الخبير (أنت) لا من الوكيل:**
   (أ) **إبقاء الكتلة المسحوبة (censored) عند pKd = 5 في Davis** — الموصى به: أبقِها، لأن حذفها يجعل MSE غير قابل للمقارنة بأي رقم منشور؛ ويُضاف تحليل A6 على الجزء غير المسحوب.
   (ب) **عدم تطبيع المتغير الهدف** — الموصى به: لا تطبيع، للحفاظ على مقارنة MSE مع الأدبيات.
   (ج) **تعريف CI المثبّت** (§ 1.3، استثناء الأزواج متساوية التسمية من `Z`) — الموصى به: ثبّته وأعلنه في Methods، وأضف Kendall τ-b عموداً ثانياً كتحوّط من اختلاف الاصطلاح بين الأوراق.

9. **تنبيه نزاهة (لا قرار، لكن يجب أن تعرفه):** ثلاثة من أرقام DeepDTA/GraphDTA المرجعية في § 11.1 **منقولة عن أوراق أخرى** تُعيد سردها ("reported from Öztürk et al. 2018")، و**GraphDTA على KIBA غير مُستخرج إطلاقاً**. قبل التقديم يجب أن يقرأ `citation-verifier` جداول Öztürk et al. 2018 و Nguyen et al. 2020 **مباشرة**. ولا يُكتب أي رقم من الذاكرة.
