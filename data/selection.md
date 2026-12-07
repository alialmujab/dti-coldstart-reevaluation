# Dataset selection — Davis and KIBA

- **Project:** `dti-deep-learning`
- **Author:** `dataset-curator`, 2026-12-05
- **Authority:** the choice of Davis + KIBA was **already locked** in
  `profile.md` § *Locked scope* and specified in `experiment/design.md` § 2.
  This document records *why* that choice is defensible and what was excluded.
  It does **not** re-open the decision.

---

## 1. The two selected datasets

| | **Davis** | **KIBA** |
|---|---|---|
| Official distribution used | DeepDTA release, <https://github.com/hkmztrk/DeepDTA> `data/davis/` | same repository, `data/kiba/` |
| Original data paper (DOI verified via CrossRef) | Davis et al. 2011, *Nat Biotechnol* 29:1046–1051, `10.1038/nbt.1990` | Tang et al. 2014, *J Chem Inf Model* 54:735–743, `10.1021/ci400709d` |
| Benchmark paper that fixed this preprocessing (DOI verified) | Öztürk, Özgür & Ozkirimli 2018, *Bioinformatics* 34:i821–i829, `10.1093/bioinformatics/bty593` | same |
| Intermediate processing paper (DOI verified) | — | He et al. 2017, *J Cheminform* 9, `10.1186/s13321-017-0209-z` (the KIBA-score transformation DeepDTA adopted) |
| **Measured** pairs / drugs / targets | **30,056 / 68 / 442** | **118,254 / 2,111 / 229** |
| **Measured** density | **100.00 %** (complete matrix) | **24.462 %** |
| Label | pKd = −log10(Kd/1e9), Kd in nM | KIBA score, transformed v2, as distributed |
| Download size | 0.95 MB | 7.71 MB |
| Download time at ~0.2 MB/s | < 1 min (actual: seconds) | < 1 min (actual: seconds) |
| Role in this study | **primary** | **second dataset / external check** |

Both were downloaded on 2026-12-05; totals and checksums are in
`data-card.md` and `D:\ResearchSystem\datasets\<ds>\MANIFEST.sha256`.

## 2. Why these two, and in this role split

1. **They are the benchmarks the claim is about.** The paper's question
   (`profile.md` § Research question) is how much of the *reported* performance of
   deep DTA models survives cold-start. Those reported numbers were earned on Davis
   and KIBA. Re-running the question on a different dataset would not test the
   claim it targets. `design.md` § 0 makes this the explicit contribution over
   Chung et al. 2026 (arXiv:2610.03456), which measured rank instability but
   **refused** to use Davis/KIBA.
2. **They are structurally complementary, which the design exploits.**
   Davis is a *complete* 68 × 442 matrix, so an entity-level split automatically
   yields the same pair-level ratio and the "fewer training pairs" confound is
   **structurally absent** (`design.md` § 8.2). KIBA at 24.46 % density has the
   confound, so the pair of datasets lets the A5 control be validated on the case
   where it is not needed and applied on the case where it is.
   They are also inverted in shape: Davis = 68 drugs × 442 targets (target-rich),
   KIBA = 2,111 drugs × 229 targets (drug-rich). Cold-drug and cold-target
   therefore mean something different in each, which is exactly what RQ5 needs.
3. **The published fold files exist**, so the R6 calibration replication
   (`design.md` § 10) can be run on the authors' own split rather than ours. Both
   fold files were retrieved and verified to partition the pair set exactly
   (see `data-card.md` § V1).
4. **Cost.** 8.66 MB total download and both fit in RAM — compatible with the
   16 GB / ~0.2 MB/s constraints in `researcher-profile.md`.

**Primary vs second-dataset.** Davis is primary because it is the smaller, complete
matrix where every structural confound is controlled by construction; KIBA is the
external check where density, drug count and label scale all change. The locked
scope treats them symmetrically in the run grid, so "primary" here means *the
dataset whose result is interpreted first*, not a difference in protocol.

## 3. What was considered and excluded (and why)

Candidates listed in `profile.md` § Scope → *Data*:

| Candidate | Status | Reason |
|---|---|---|
| **BindingDB** | **excluded from this cycle** | `profile.md` explicitly defers it to the full paper ("add … BindingDB + BIOSNAP"). It is also orders of magnitude larger, which breaks the < 50 MB download and the 24.7 GPU-hour budget. |
| **BIOSNAP** | **excluded from this cycle** | same clause of `profile.md`; also binary interaction, not affinity regression — it would add a second task to defend. |
| **DrugBank** | excluded | binary/known-interaction data, not affinity; licence is restrictive for redistribution. |
| **Human / C. elegans** | excluded | binary classification benchmarks with a well-known negative-sampling artefact; out of a regression study's scope. |
| **mDavis** (Atas Güvenilir & Doğan 2023) | excluded, deliberately | it is Davis **with the censored pKd = 5 mass filtered out**. A legitimate dataset, but a *different* one: our MSE would stop being comparable to every published Davis number. Researcher decision 8(a) keeps the censored block. Recorded here so the difference is never confused with a preprocessing bug. |
| **Agboola 2026's cleaned Davis (25,772 pairs)** | excluded as the working copy | it is a de-duplicated variant; `design.md` § 2.3 treats its 25,772 figure as the *expected consequence* of entity collapsing, not as the canonical release. We keep 30,056 and record the duplicate groups instead (see `data-card.md` § Duplicates). |
| **TDC (`tdc.multi_pred.DTI`)** | **not used as a source**, cross-check only | `design.md` § 2.2 ranks it second. In the event it was not needed: the DeepDTA release reproduced the design's expected counts **exactly** (V1 and V2 both pass), so no tie-break was required. `PyTDC` is not installed in the research environment and was not installed, avoiding an unnecessary dependency and download. **This is a deviation from § 2.2 item 2 and is flagged, not hidden.** |

## 4. Known weaknesses of the selected data (carried into Limitations)

These are real and must appear in the manuscript; they are *not* reasons to switch
datasets, because the study is explicitly *about* these benchmarks.

1. **Kinase-only.** Both are kinase-inhibitor panels. No claim may generalise to
   other protein families. Chung et al. 2026 raise exactly this objection.
2. **Davis is 69.6 % censored** — 20,931 of 30,056 pairs sit at the assay ceiling
   pKd = 5 (Kd = 10,000 nM), i.e. "no measurable binding". The constant predictor
   therefore already reaches **MSE 0.8005** on the full Davis set (measured). Any
   MSE column without that floor printed beside it is uninterpretable.
3. **Davis sequences do not encode the mutations.** 442 target IDs carry only
   **379 distinct sequences**; e.g. all 15 `ABL1*` IDs share one byte-identical
   sequence while their labels differ by up to **4.75 pKd units** (measured). A
   sequence-based model cannot in principle separate them. This is an irreducible
   noise floor on Davis, and the reason the cold-target split here groups on the
   *sequence*, not the ID.
4. **KIBA has duplicate molecules.** 2,111 drug IDs reduce to **2,068 distinct
   InChIKeys**; 288 (drug-group, target) cells carry conflicting KIBA scores with a
   median spread of 0.151 and a maximum of 2.78 (measured).
5. **Small drug count on Davis (68).** Cold-drug folds hold out 13–14 drugs; the
   fold-to-fold variance will be large and must be reported per fold (risk R5).
6. **Age and provenance chain.** The labels are from 2011/2014 assays; the copy we
   use has passed through He et al. 2017 and Öztürk et al. 2018 before reaching us.
   We did not re-derive the KIBA transformation (`design.md` § 1.1 forbids it).

## 5. Literature usage (honest statement of what was and was not checked)

`design.md` § 11.4 already records that **Lacuna's curated benchmark graph contains
no Davis/KIBA drug–target-affinity cohort** (`search_benchmarks("Davis")` returns
only the DAVIS video-object-segmentation family), so no "number of papers / best
published score" table can be produced from that tool for these datasets. The
reference numbers available to this project, with their provenance and their
third-party-restatement caveat, are in `design.md` § 11.1–11.3 and are **not
duplicated here** — `citation-verifier` must read Öztürk et al. 2018 Table 2/3 and
Nguyen et al. 2020 Table 2 directly before any of them is printed.

What this pass did verify independently against the DeepDTA paper's own text:
Davis = 442 proteins / 68 compounds / 30,056 interactions and KIBA = 229 proteins /
2,111 compounds / 118,254 interactions (Table 1), both matching our files exactly.
