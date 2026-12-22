# Experiment Design — Cold-start re-evaluation of deep learning models for drug–target affinity prediction on Davis and KIBA

- **Project:** `dti-deep-learning`
- **Author of this document:** `experiment-designer`, 2026-12-05
- **Locked title / scope:** `projects/dti-deep-learning/profile.md` § `Title`, § `Locked scope`
- **Inputs read:** `researcher-profile.md`, `profile.md`, `literature.md` (94 refs), `reports/contested-refs.md`, `templates/cs-experiment-checklist.md`
- **Status:** protocol approved by the researcher 2026-12-05 (`profile.md` § Protocol approval). **Revision 4 (2026-12-08) raises the HPO trial budget, adds an early-stopping floor, and re-estimates the total from measured per-epoch times: the budget decision in § 13 item 14 blocks the HPO block and the main grid.** The § 9.0.3 timing gate must run first; it costs ≈ 15 min.
- **Revision 8 (2026-12-14) — the grid is complete and five audits deep.** Four rulings taken *after* reading the results, each with its admissibility stated: the R6 comparability block is re-specified and must be re-run (§ 10.2), § 8.4.2 condition 2 is reworded to G5's vocabulary and `src/a5_control.py` must change to match (§ 8.4.2 cond. 2, J2), the `ν_share` gate gains a sixth condition (§ 8.4.2 cond. 6, J3), and § 11.4's Lacuna claim is corrected (J6). **Open items requiring the researcher: the 4 → 20-run strengthening of § 10.2 item 7 (the researcher has since fixed R6 at four runs; recorded as declined unless he reopens it).**
- **Revision 8g (2026-12-19) — the calibration verdict, and it costs us a model.** § 11.3 item 2 discharged: measured against the study's own run-to-run movement, **DeepDTA is 0.41 × (Davis) and 0.14 × (KIBA) from its published values — inside the noise — while GraphDTA is 6.29 × and 10.55 × away.** `M2_graphdta` is **demoted** to a re-implementation with a documented calibration divergence (**§ 11.5**); its 12 primary tests keep consuming α but carry no claim about the published architecture, and **the family stays at 36 — dropping them would make every surviving p-value more significant, which is forbidden** (S4). **The central cold-drug reversal survives and never depended on GraphDTA**: four Holm-rejected tests over `M1_deepdta` and `M3_mlp` on both benchmarks (S5). Table 7 carries a prohibition on reading any DeepDTA difference as a difference (**§ 11.6**). Two travelling literature numbers corrected (§ 11.1 GraphDTA-Davis → **0.893 / 0.229**; § 11.2's #16 attribution). § 10.2 item 8(d) **triggered**, item 8(e) **struck**.
- **Revision 8f (2026-12-18).** Peer review found, and seven audits had missed, that the run-to-run bound's reference cell **is the grid's one remaining under-searched cell** (`kiba/random M1_deepdta`, 8 distinct configurations of 12) — so the reading limit is **too lenient, in our own favour**. Verified from `study.db`; the sensitivity is measured at **one row** (`davis/coldtarget M1_deepdta` vs `C1b`, flipping at 1.02 × the pinned ratio); **`r` keeps its denominator because recomputing it on the clean cell would unflag six Davis tests** (§ 10.3a item 6a–6b). The peer reviewer's objection that revision 8c's loosening **cannot be cured by disclosure** is recorded as **standing and unanswered**, with the Davis repeat measurement named as the only thing that would answer it. **Eighth instance of the cross-clause family — and the second since I wrote the clause that forbids it.**
- **Revision 8e (2026-12-18).** Audit 7 cleared the grid to write with four design-text majors, all fixed here: 8d's correction **had not reached the changelog it was correcting** (N4, N5 and this summary line — the seventh instance of the cross-clause family, and rule 3 gains clause 4); the counterfactual family is **four** conventions, not two, with the SD form pinned at `3.700510 ×` → **14 of 18** (and `4 ×` → **15 of 18**), and "2 of 18" identified as the **untransported** convention mislabelled; **§ 10.3a items 4a/4b name the two decisive rows** — one restored Davis claim below 3 × on every convention (`davis/coldtarget M3_mlp` vs `C2`) and the one claim the gate gives up (`kiba/random M3_mlp` vs `C1b`, 1.30 ×); and the two replacement constraints are **rescoped to what they measurably do** (sign consistency removes no adjective; the floor constraint holds on `davis/colddrug` only). **All four move the paper toward claiming less or disclosing more.**
- **Revision 8d (2026-12-17).** Two counterfactual figures in § 10.3a were wrong and are corrected against the artefacts: the fractional form would have flagged **10 of 18** Davis primary tests, not 2, and the ruling restores **14 of 18**, not 12. Both corrections run **against the ruling's comfort**; neither changes anything operative (the implemented Davis count is 0 of 18 either way). The counterfactual's definition is now pinned, and **operating rule 3 gains clause 3: a figure this document makes mandatory in the paper must be recomputed by its author, whoever supplied it.**
- **Revision 8c (2026-12-16).** The two "scale-free transports" of the run-to-run bound that revision 8b named for Davis are **not** two views of one quantity: the SD-multiple form is **invalid** (it carries split-identity variance, which § 4.3 defines as a different source and § 7.1's bootstrap already prices in) and the fraction-of-mean form is an unsupported three-way extrapolation. **No numerical run-to-run limit applies outside `kiba/random`;** every other cell carries a qualitative limitation with per-fold sign consistency and its own measured constraints (**§ 10.3a**). This **restores directional adjectives to ~~12~~ 14 of Davis's 18 primary tests** *(corrected in 8d; this summary line was missed by that correction and is fixed in revision 8e, Q1)* — the permissive direction, disclosed as such. **Of those 14, only 8 are Holm-rejected claims**, and one of the 8 is below 3 × on every convention (§ 10.3a item 4a).
- **Revision 8b (2026-12-16).** Audit 6 (C3) found four complete **repeat runs of published cells at an identical configuration, seed and training-code generation** in `rerun-archive-kiba-colddrug-M1-deepdta/stray-duplicates-84f435f/` — the instrument § 9.6 and § 10.2 item 10 both asserted this study does not possess. Both assertions are **struck as false** (L1). The researcher decided on 2026-12-16 to **publish the four pairs as the study's measured bound on run-to-run variation** (`profile.md` item 3); the protocol for doing so, including what it forbids, is **§ 10.3**. Audit 6's M3 is ruled in favour of J4 (**§ 8.4.2, L6: three A5 components withdrawn**).
- **Revision 8a (2026-12-15).** The R6 re-run of § 10.2 item 4 **has been executed**. One leg of revision 8's own admissibility argument for it ("weakly dominant in convergence") was measured **false** and is struck: `cudnn.benchmark = True` means two invocations of one cell are not one trajectory (§ 9.6). The ruling stands on its remaining three legs plus a parameter-free replacement (§ 10.2 item 5); the direction of the change is now **measured, not predicted** (§ 10.2 item 6: three better, one worse); the superseded rows are provenance and not an ablation (§ 10.2 item 9); run-to-run variance is **unmeasured and unmeasurable from what is on disk** (§ 10.2 item 10, § 9.6).

---

## Changelog

### Revision 8g — 2026-12-19 (`experiment-designer`) — the calibration verdict: DeepDTA lands in the published regime, **GraphDTA does not**, and one of the three models is demoted

> **The most consequential ruling in this document, and the clause that forced it was written before the number existed.** § 11.3 item 2 is discharged; `citation-verifier` read all four reference values from the publishers' own tables. Measured against the **one noise quantity this study has** (run-to-run movement 0.0125166, § 10.3): DeepDTA is **0.41 ×** and **0.14 ×** from its published values, GraphDTA **6.29 ×** and **10.55 ×**. § 10.2 item 8(d) pre-committed the response to exactly this outcome, which is why no choice was made after seeing it — and item 8(e), which I wrote as reassurance, is withdrawn because once the comparator existed it pointed the other way.
>
> **Cross-clause read-back (rule 3):** § 0, § 7.3.1 (the generating rule and the test numbering), § 7.3.3, § 8.4, § 10 R6, § 10.2 items 1 and 8(a)–(e), § 10.3 (the movement), § 10.3a, § 11.1, § 11.2, § 11.3 items 1–3, § 10.1 consequence 3. **Clause 3 observed:** the four gaps, the test numbering, the surviving claim set, the A5 scope and the own-split comparisons were all recomputed here from `results/r6_calibration.json`, `results/stats.csv` and `results/main_table.csv`; the four published values are recorded as **`citation-verifier`'s readings from the original tables**, not as established by the brief.

| # | Change | Decision and basis |
|---|---|---|
| **S1–S2** | **New § 11.5 with the calibration table in multiples of the measured movement.** "Lands in the published regime" is the strongest phrasing allowed for DeepDTA; **"matches"/"reproduces" forbidden** (a gap inside the noise is absence of evidence of difference). **The protocol difference cannot carry the GraphDTA gap:** our fold-5 validation carve-out is a real ~20 % training-data deficit, but **it applies to both R6 arms and the failure appears in only one** — DeepDTA is *better* than published on Davis under the same handicap. GraphDTA's published figure is moreover a **single untuned a-priori run like ours**, so the excuse available for DeepDTA's five-model tuned mean is not available here. What is **unmeasured and must be said**: we have no run of our GraphDTA on the full published training set, so the deficit is not excluded as a *contributor* — only as a sufficient explanation, and **it may not be used to retain a claim the calibration does not support** | The gaps recomputed here: −0.005150 / +0.001813 / +0.078697 / +0.132019, i.e. 0.41 / 0.14 / 6.29 / 10.55 × the movement and −2.0 % / +0.9 % / +34.4 % / +89.8 % of published |
| **S3** | **`M2_graphdta` demoted from a model under test to a re-implementation with a documented calibration divergence**, with the scope enumerated: its **12 primary tests** (#2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 — 7 Holm-rejected) relabelled *not calibration-supported*; its **4 pooled A5 rows** caveated; **RQ5 τ / Friedman** keep their computed values with an M2-excluded **sensitivity** only. § 0 gains a scope correction so the contribution statement cannot be read as "three models re-evaluated" | The demotion is also recorded as **removing a finding that cut against us** — § 8.4's "δ dominates for GraphDTA specifically" in `davis/C1` and `kiba/C2`. A hypothesis-contradicting result lost to a demotion must be reported as lost, not quietly dropped |
| **S4** | **The pre-registered family stays at 36 and the corrections stay as computed — the tempting move is forbidden.** Dropping GraphDTA's 12 tests would cut Holm's within-cell `m` from 6 to 4 and BH's family from 36 to 24, making **every surviving p-value more significant**, i.e. converting our own calibration failure into statistical strength. GraphDTA's tests **continue to consume α** while being uninterpretable as claims about GraphDTA | § 7.3 fixed the family before the grid ran (revision 5); a calibration result is not a licence to reopen it. This is the single most self-serving move available here and it is closed explicitly |
| **S5** | **The central cold-drug reversal SURVIVES, and GraphDTA was never load-bearing for it.** Four Holm-rejected tests over two architectures and two independent benchmarks carry it: **#7** (+0.081063) and **#9** (+0.121329) on Davis, **#25** (+0.121790) and **#27** (+0.066592) on KIBA. On Davis, GraphDTA's own cold-drug test **#8 was never Holm-rejected** (p_adj = 0.0648), so GraphDTA contributed exactly **one** Holm-rejected row (#26). **19 of the 26 Holm-rejected primary tests survive** | Recomputed from `stats.csv`. The claim set must be **restated over `M1_deepdta` and `M3_mlp`**, as peer review suggests |
| **S6** | **A correction to the commissioning brief — ninth instance of the travelling-number family.** The affected cold-drug tests were given as "26 and 28"; **#28 is `M1_deepdta` vs `C2_ligand_only`, not a GraphDTA test**. The GraphDTA cold-drug tests are **#8, #11 (Davis)** and **#26, #29 (KIBA)**; "25 and 27 survive" is correct | Numbering reconstructed from § 7.3.1's generating rule and validated against `results-analysis`'s independently published "#25 = M1 vs C1b" / "#28 = M1 vs C2". **Nothing downstream was affected because the numbering was recomputed rather than copied** — the first time rule 3 clause 3 has caught an error on the way in rather than after the fact |
| **S7** | **New § 11.6: Table 7 may be printed, under a prohibition.** **No DeepDTA difference may be read as a difference in either direction** — in particular our Davis 0.255850 being numerically below the published 0.261 is **not** evidence our implementation is better: the gap is 0.41 × the movement. One admissible sentence is given verbatim, plus a requirement that the caption carry the three protocol differences and the verifier's own judgement that the comparison is fair **in the evaluation pairs only** | The favourable misreading is the one a reader will reach for, and it is ours to forbid rather than the writer's to resist |
| **S8** | **§ 11.1's GraphDTA-Davis figure corrected: ~~0.888 / 0.232~~ → CI 0.893 / MSE 0.229** (Nguyen et al. 2021 Table 2, GIN), with the superseded value retained and relabelled as **HiF-DTA's third-party re-run** | **A travelling number of exactly the tracked family, and it had reached a mandatory table**: it entered labelled "third-party reported" and would have been read as the publishers' figure by anyone not re-reading the caption. § 11.3 item 2 existed to catch this and did — on discharge rather than on entry |
| **S9** | **§ 11.2's attribution for #16 corrected:** it is credited with **KIBA** and a **cold-pair** regime it does not have; its datasets are **Davis and PDBbind v2019** and its regimes **cold-drug and cold-target only** (verified from full text). The same error is in `literature.md` #16 and must be fixed there | Nothing in this design depended on it — the cell was `not retrieved` either way — but the error would have travelled into the Related Work |
| **S10** | **§ 10.2 item 8(d) marked TRIGGERED (and wider than it anticipated: both benchmarks, not KIBA only); item 8(e) STRUCK** | (d) pre-committed the response before the number existed and is the reason this ruling involves no post-hoc choice. (e) is withdrawn rather than reinterpreted — *a clause written to comfort should not be rewritten to accuse* |

**Direction: every ruling here moves the paper down.** It loses 7 Holm-rejected tests from its interpretable claim set, one of three models as a model, the GraphDTA A5 decomposition finding, item 8(e)'s reassurance, and any favourable reading of its own DeepDTA figures; it gains two corrected literature values and one prohibition. **Nothing moves up — and the one thing it keeps is the claim it was written to make** (§ 11.5 S5).

### Revision 8f — 2026-12-18 (`experiment-designer`) — the run-to-run bound's reference cell is the grid's one under-searched cell: the chain is real, it is one row wide, and the proposed cure is worse than the disease

> **Found by peer review, missed by seven audits and by me.** The two facts — that `r`'s denominator is `kiba/random M1_deepdta`'s mean, and that this cell is the only remaining § 10.1 D2 cell at 8 distinct configurations of 12 — were **each printed and never joined**. That is exactly the failure shape rule 3 clause 4 names (presence, not dependence), two revisions after I wrote that clause, and it is the **eighth** instance of the family. The chain is anti-conservative **in our favour**: under-search inflates the mean ⇒ smaller `r` ⇒ larger multiples ⇒ fewer tests flagged.
>
> **Cross-clause read-back (rule 3):** § 10.1 D2, § 10.3 items 1–8 and its pair table, § 10.3a items 1–6 (and 4a/4b), § 9.6, § 6.4's equal-budget guarantee, § 7.1. **Rule 3 clause 3 observed:** every figure below recomputed by me from `main_table.csv`, `stats.csv` and the Optuna `study.db` files; the coordinator's 0.060482 precedent was **not** transported, only used to bound the arithmetic as instructed.

| # | Change | Decision and basis |
|---|---|---|
| **R1** | **The chain is confirmed real in direction, and its magnitude is now measured as a *sensitivity* rather than estimated as a correction: one row.** § 10.3a gains **item 6a**. The D2 census was verified independently from `runs/hpo/kiba_random_M1_deepdta/study.db` (**12 terminal trials, 8 distinct vectors**) and `..._M2_graphdta/study.db` (**12 of 12**) | The indicative scale comes from the *same cell's* fully-searched adjacent architecture: `M2_graphdta` 0.171277851 vs `M1_deepdta` 0.174735847, a gap of **+0.003458**. Correcting the denominator by that gap moves `r` 0.0716317 → 0.0730780 (**+2.0 %**) and the Davis fractional count **10 → 11**. The single flipped row is `davis/coldtarget M1_deepdta` vs `C1b`, which **flips at `r` = 0.073073 = 1.02 × pinned**; the next nearest row needs ≥ 15 %. **The true penalty remains unknown; the sensitivity is one row, and it is the row 8e already named as boundary-sensitive.** A **dilemma** limits the objection further: `r` is a ratio of two quantities from one cell, so if movement scales with MSE level — the premise that would license a fractional transport at all — `r` is invariant to the under-search; if it does not scale, N2 already withdrew the form. The chain survives only in its third form (search quality moving mean and movement by *different* factors), which is unmeasured and is recorded as the residual |
| **R2** | **`r` keeps the `M1 f1` denominator — and recomputing it on the clean cell would be worse by a factor of 2.7, in the anti-conservative direction.** Option 2 as put to me is a trap: switching to the fully-searched `M2_graphdta` also switches **which pair defines the bound**, and `M2`'s movements are 3–4 × smaller (0.003681, 0.004535 vs 0.007154, 0.012516), so `r` falls **0.0716317 → 0.0264774 (0.370 ×)** and the Davis count **10 → 4**, KIBA **8 → 5**. Curing a one-row deficit by unflagging six tests is not a cure. Option 3 is adopted **in addition**: the denominator is declared uncertain and the limit indicative | Among the four measured pairs, `M1 f1` is **the most conservative available** (largest movement ⇒ largest transported unit). The honest summary now in the document: *we use the strictest pair we measured and it is still probably one row too lenient* |
| **R3** | **The joined disclosure is required at all four places that name the reference cell or its movement** — § 9.6, § 10.3's pair table, § 10.3a item 6a, and the `r` row of item 6's pinned table — with the exact sentence given in item 6a | Rule 3 clause 4: the test is **presence, not dependence**. Both facts were already disclosed; the defect was that a reader had to join them |
| **R4** | **§ 10.3a gains item 6b: the peer reviewer's objection to revision 8c is recorded as STANDING AND UNANSWERED.** A reading limit was loosened after the rows it would restore were visible, by the party whose claims it restored. The document now states that **none of item 5's three mitigations meets that objection** (they establish the argument is sound, not that it was unmotivated), that **the two self-imposed costs of items 4a/4b are evidence of good faith and not of correctness**, and that **what would answer it is a Davis repeat measurement, not prose** | **No run is proposed** — the researcher has twice declined (`profile.md` items 2 and 3) and this ruling treats that as settled; the answer *condition* is recorded so it is available if he reopens it. Peer review's judgement that N1's `0.614704` reductio and N2's best-epoch mechanism argument are arguments **from measurement** and survive hostile reading is recorded as the reason the ruling stands **despite** the objection, not as a reply to it |
| **R5** | **Item 4b is qualified rather than reassured.** The withdrawal of `kiba/random M3_mlp` vs `C1b` uses **member 1**, in which `r` does not appear, so the chain cannot touch it — **but it does not follow that it "stands more firmly"**: 4b is sensitive to the *movement*, measured on the same under-searched cell, whose response to search quality is **unmeasured and of unknown sign**. A smaller true movement would raise 1.30 × toward 3 × and could un-withdraw the claim | The coordinator's expected direction holds for the fractional form and **not** for the gate that actually bites. Stated narrowly rather than adopted, as asked |

**Direction: every change here moves the paper toward claiming less or disclosing more.** R1 and R3 tell the reader the limit is probably too lenient and name the row that would flip; R2 refuses the one option that would have unflagged six tests; R4 prints an objection to our own ruling that we cannot answer; R5 withdraws the reassurance I was invited to give. **Nothing operative changes:** the pinned `r`, the 10-of-18 count, every estimate, interval, Holm and BH decision, and both flag counts (Davis 0, KIBA 1) are unchanged.

### Revision 8e — 2026-12-18 (`experiment-designer`) — 8d's correction did not reach the changelog it was correcting; plus the SD convention pinned, the one unsafe restored claim named, and the two replacement constraints cut down to what they measurably do

> **Seventh instance of the family, and it is inside the correction itself.** Revision 8d struck "2 of 18" → 10 and "12 of 18" → 14 **in § 10.3a**, and P4 recorded that the consequences were "checked clause by clause: § 10.3a items 2, 3 and 4". The check covered the section and **not the changelog row it was correcting** — N4 and N5 — nor `design.md:10`, the top-of-document summary a writer meets first. So the two wrong figures survived in the three places most likely to be copied, which is **the exact path "2 of 18" itself travelled into this document**. Fixed in Q1. The lesson is now in rule 3: a correction is not complete until the clauses that *state* the corrected figure are enumerated, and the changelog row being corrected is the nearest clause of all, not an exempt one.
>
> **Cross-clause read-back (rule 3) for this revision:** § 10.3 items 1–8, § 10.3a items 1–6, § 9.6, § 4.3, § 7.1, § 7.3.2 (what `M3` vs `C2_ligand_only` is), § 10 R5, § 11.0, and `design.md:10`. **Rule 3 clause 3 observed:** every figure below was recomputed by me from `results/stats.csv`, `results/main_table.csv` and `results/per_fold.csv` with the research interpreter; the auditor's figures were used only as a check-target. **All seven of his reproduce**, and one further consequence he did not state is added (Q3, item 4b).

| # | Change | Decision and basis |
|---|---|---|
| **Q1** | **Three missed strikethroughs fixed (audit 7 A):** `design.md:10`, changelog **N4** and changelog **N5** now carry 8d's corrections (`2 → 10`, `12 → 14`, `→ 2` → `→ 0`) with the struck values visible | `tables.md` already printed both figures correctly, so the exposure was confined to a writer sourcing from the changelog. That is precisely the path that produced the error, which is why this is recorded as the seventh instance rather than as a typo |
| **Q2** | **The counterfactual family has FOUR members, and "2 of 18" was never wrong arithmetic — it was the *untransported* convention mislabelled as the fractional one.** § 10.3a item 6 now enumerates all four with their definitions and both datasets' counts. **The SD convention is pinned** (audit 7 B): ratio `0.0125166 / 0.0033824 = 3.700510` (what `analysis/s10` implements) → **14 of 18**; the literal `4 ×` used by § 10.3 item 1 and by § 10.3a item 1's own reductio → **15 of 18**. **The Methods prints all four, and wherever one figure is unavoidable it is 14 of 18 with 15 of 18 beside it**, because refuting with one convention and counting with another is indefensible unless stated | Recomputed: Davis **raw 2 / frac 10 / SD@3.7005 14 / SD@4× 15**; KIBA **5 / 8 / 13 / 13**; all eight invariant to whether the numerator is the exact movement `0.012516624862213832` or the rounded `0.012517`. The row that moves between members 3 and 4 is `davis/random M1_deepdta` vs `C1b` (3.06 × vs 2.83 ×). **Member 1 is the *correct* convention on KIBA** (same dataset and label scale, no transport needed), which is why "19 of 36 under the superseded implementation" decomposes as **14 Davis (member 3) + 5 KIBA (member 1)** — now checkable rather than asserted |
| **Q3** | **New § 10.3a items 4a and 4b: the two rows that decide whether this section is honest, named in the design rather than left to be discovered (audit 7 C).** **4a** — of the 14 restored Davis tests only **8 are Holm-rejected**; seven of those eight run **4.34 × to 16.13 ×** the raw movement and clear 3 × on all four conventions, and the eighth, **`davis/coldtarget M3_mlp` vs `C2_ligand_only` (−0.036339 [−0.059852, −0.020509], 5/5 signs), is below 3 × on every convention including the untransported one (2.90 ×)** — and it is, by § 7.3.2, **the family's only strictly interpretable single-factor ablation** and the carrier of the cold-target shortcut claim. **Ruling: reported with magnitude, interval and sign census, but no directional adjective in the abstract or conclusions.** **4b** — confining the numerical limit to `kiba/random` leaves **exactly one flagged test in the grid**, `kiba/random M3_mlp` vs `C1b` at **1.30 ×**, Holm-rejected — and there **no transport argument is needed at all**, so it is the bound's most defensible application and **a claim the paper gives up** | 4a is a restriction my own ruling would otherwise have lifted; 4b is the only claim the gate removes. Both are stated because § 10.3a's credibility rests on its hardest cases, not its comfortable ones. 4b was not in the audit's list — it follows from my own ruling and I found it while recomputing |
| **Q4** | **The two replacement constraints are cut down to what they measurably do (audit 7 D).** Sign consistency: census **14 at 5/5, 3 at 4/5, 1 at 2/5**; the single 2/5 is `davis/random M3_mlp` vs `C1b` (p = 0.8185, already comparable), **no 4/5 row is Holm-rejected**, and **every Holm-rejected Davis test is 5/5** — so it **removes no Davis adjective** and "the honest replacement for a transported threshold" is withdrawn as an overstatement; it is a **corroboration worth printing, not a gate**. "The cell's own measured limitations" is **confined to `davis/colddrug`**: 68 units and 6 of 6 upper ends above the floor there, against **379 units / 0 of 6** (`coldtarget`, best setting 0.349538 *below* its floor) and **30,056 units / 0 of 7** (`random`, weakest setting still 0.076827 below) | Both recomputed here; the per-cell unit counts from `stats.csv` and the floor pattern verified from `main_table.csv` against audit 6 M4's interval counts. **Item 5 now carries the net-effect admission in the auditor's own terms:** the withdrawal is correct and its four legs hold, **but it moves 8 Holm-rejected Davis tests off a numerical gate onto constraints that, outside `davis/colddrug`, are disclosure rather than restraint** — and the paper must print that balance sheet, not only the withdrawal |

**Direction: all four changes move the paper toward claiming less or disclosing more.** Q1 replaces two figures with larger, less flattering ones in three more places; Q2 adds a convention that flags *fewer* tests (member 1) **and** one that flags more (member 4), and forbids quoting either alone; Q3 strips an adjective from one Holm-rejected Davis claim and gives up a Holm-rejected KIBA claim outright; Q4 removes two overstatements about how much restraint the replacement constraints supply. **Nothing operative changes:** no estimate, interval, Holm or BH decision moves, and the implemented flag counts (Davis 0, KIBA 1) are unchanged by this revision.

### Revision 8d — 2026-12-17 (`experiment-designer`) — two counterfactual figures in § 10.3a were wrong; both corrected against the artefacts, both in the uncomfortable direction

> **Where "2 of 18" came from, stated because it is the point.** I did not compute it. It arrived in the brief that asked for revision 8c (*"under the fraction-of-mean form alone only 2 would be"*), I used it to characterise one of the two transports, and I then made it **mandatory in the Methods** without recomputing it. Recomputed, it is **10 of 18** — and the paper's own leaning Davis effect (`davis/colddrug M3_mlp` vs `C1b`, +0.121329) flags at **2.44 ×** under that form, which I could have checked with one division before promoting the figure. This is the same failure as revision 8b's "no two runs share a configuration", in a new costume: **a quantitative claim about the artefacts accepted without enumerating them.** The last time it was a negative I asserted; this time it was a number I inherited. Operating rule 3 is extended accordingly (§ 12 rule 3, clause 3).

| # | Change | Decision and basis |
|---|---|---|
| **P1** | **§ 10.3a item 6: the fractional counterfactual is corrected from ~~2~~ to 10 of 18**, and item 1's worked figure from ~~0.052718 (11.7-fold)~~ to **0.049627 (12.4-fold)**. **`results-analyst` is right on both.** | Recomputed independently here, not taken on report: the analyst's unit 0.049627 on `davis/colddrug M3_mlp` vs `C1b` implies `r = 0.049627 / 0.6928605 = 0.07163`, i.e. the movement divided by a **cell** mean of 0.174754 — which is exactly how § 9.6 and § 10.3 word the ratio ("≈ 7 % of that cell's **published mean**"). My 0.052718 used a third convention (7 % of the setting's *own* mean) and his is the one that matches the design. The flag verdict is identical under all three conventions (multiples 2.30–2.44, all < 3). My own reconstruction of the Davis rows gives 1.68 / 2.31 / 2.44 (colddrug vs `C1b`), 1.37 / 1.28 (coldtarget M2/M3 vs `C1b`) and 0.04 (random M3 vs `C1b`) — **consistent with 10 of 18** |
| **P2** | **§ 10.3a item 5: the restored count is corrected from ~~12~~ to 14 of 18.** | "12" was `14 − 2` and silently presupposed the fractional form *remaining* in the flagging role — which **N2 removes**. With no numerical limit on Davis the implemented count is **0 of 18**, so the full 14 are restored. **Direction: this makes my own ruling more permissive than I described it**, which is the uncomfortable direction and is now stated as such in item 5 |
| **P3** | **§ 10.3a item 6 gains a pinned definition of the fractional counterfactual** — numerator (`\|ΔMSE\|` from `stats.csv`, not a difference of cell means), the ratio `r = 0.012517 ÷ cell mean = 0.07163` **with the cell-mean denominator pinned and flagged for confirmation against `main_table.csv`**, the per-test denominator (mean of the two comparators' cell means; setting-A-only verified to give the same count; the third convention withdrawn), the `< 3 ×` threshold, and the scope (**tests, not cells; all 18, including the three whose comparator publishes no mean**). Plus a **boundary caution**: `davis/coldtarget M1_deepdta` vs `C1b` sits at ≈ 3.06 ×, so the count is sensitive by one row and **the per-row multiples must be printed, not only the total** | The disagreement was *both* an arithmetic error and a specification gap: "2 of 18" was never defined well enough to be checkable, and a mandatory Methods figure that a reader can refute with one subtraction invites them to recheck everything else — the coordinator's reasoning, adopted verbatim |
| **P4** | **Nothing operative changes, and this is stated rather than assumed.** No estimate, interval, Holm or BH decision moves; the implemented Davis count is **0 of 18** either way, because N2 removed both forms from the flagging role; the "19 of 36 under the superseded implementation" figure stands (14 Davis + 5 KIBA), since on Davis the fraction-flagged rows are a **subset** of the SD-flagged ones | Checked clause by clause: § 10.3a items 2, 3 and 4 do not reference either corrected figure; item 1's refutation strengthens slightly (12.4-fold rather than 11.7); § 10.3 items 1–8, § 9.6 and § 10.2 are untouched |
| **P5** | **The case for N2 does not weaken — it strengthens, and I checked this rather than assuming it.** The coordinator's note is right: at 10 of 18 the fractional form was **never the lenient option** item 6 made it read as, so N2 never rested on that leniency. Two forms purporting to transport one quantity and disagreeing **14 versus 10 on the same 18 tests** is direct evidence that neither is a measured relationship | § 10.3a item 1's four reasons are independent of the counterfactual counts: § 4.3's definition of the SD, § 10.3 item 3's prohibition, § 7.1's double-counting, and the 0.6147-vs-floor reductio. None of them cites 2 or 12 |

### Revision 8c — 2026-12-16 (`experiment-designer`) — the Davis transport of the run-to-run bound: one of my two "scale-free forms" was invalid, and neither may be used on Davis

> **Cross-clause read-back, as operating rule 3 now requires (§ 12 rule 3).** Clauses this ruling presupposes, each read against it before deciding: **§ 7.2.1** (MSE may not cross the two label scales — the reason a transport was wanted at all); **§ 10.3 items 3, 4, 5** (the SD is not the run-to-run quantity; the 3 × flag; the one-sided bound); **§ 9.6** (the mechanism: `cudnn.benchmark`, non-bit-wise reductions); **§ 4.3** (what the printed ± SD *is*); **§ 7.1** (what the grouped bootstrap already prices in); **§ 6.5 + revision 7's measurement and audit 6's convergence census** (where optima sit on Davis cold cells); **§ 11.0** (the Davis censored mass); **§ 10 R5** (the Davis cold-drug fold-reporting requirement); **§ 10.3 item 2** (no extrapolation to Davis or the cold regimes). **Two of them refute a clause I wrote one revision earlier**, which is the first time the read-back has caught something before an auditor did.

| # | Change | Decision and basis |
|---|---|---|
| **N1** | **The "≈ 4 × the fold-to-fold SD" transport is withdrawn outright** (§ 10.3 item 4 struck, item 3 scoped). Not as the stricter of two defensible options — **as invalid.** It is retained only as what it always was: a *descriptive* comparison on the one cell where both quantities were measured | Four independent reasons, in § 10.3a item 1. **§ 4.3 defines the printed SD as split-identity variance** and states *before any run* that Davis cold-drug's variance "is dominated by which 14 drugs happened to land in test"; **§ 10.3 item 3** forbids substituting the two "in either direction", which this transport does one item later in my own section; **§ 7.1's grouped bootstrap already resamples the grouping entities**, so split-identity variance is inside the published intervals and an SD-based limit would charge it twice while leaving training-run variability uncharged; and **the arithmetic refutes it** — on `davis/colddrug M3_mlp` (0.753119 ± 0.153676) the SD form yields a "noise limit" of **0.614704** against a floor of 0.806604 and in-cell effects of +0.081…+0.121, i.e. it declares the paper's own subject unmeasurable. **The coordinator's reading was offered to be tested; it survives, and this document had said so twice before I contradicted it** |
| **N2** | **The fraction-of-mean form does not inherit the role: no numerical transport to Davis — or to any cell outside `kiba/random` — is admissible.** The numerical limit is confined to the dataset **and** regime where it was measured | It is right for a change of label *units* (MSE and its movement both scale with *c²*) and unsupported for the three other things that differ at once: Davis's 69.64 % censored mass (§ 11.0), the regime (§ 10.3 item 2 already forbids the cold regimes), and — decisively — **the mechanism, against which there is positive evidence**: the movement came from checkpoint-selection instability deep in long trajectories (best epochs 122→98, 100→79, 138→85, 106→89), while § 6.5/revision 7 measured **all five `davis/coldtarget M3_mlp` folds stopping at the 30-epoch floor with best epochs 5–14** and audit 6 counts 25 such runs grid-wide. Three simultaneous extrapolations, one against measurement, is the extrapolation § 10.3 item 2 forbids in different units |
| **N3** | **New § 10.3a item 4: the qualitative limitation is given teeth** so that "no number" does not become "no constraint" — (1) the "measured only on `kiba/random`; unmeasured here and may be larger or smaller" sentence in the **same paragraph** as any directional claim; (2) **per-fold sign consistency printed beside every such effect** (measured on the cell itself, zero GPU, already in `per_fold.csv`, and it discharges § 10 R5 on Davis cold-drug); (3) the cell's **own** measured limitations, which on Davis are stronger than any transported bound — 68 resampling units, and audit 6 M4's finding that **all six** settings' pooled BCa upper ends cross the floor | An unmeasured quantity is not a small one (§ 10.3 item 8: we measured the *smaller* of the two perturbations a reader might mean). **The strictness on Davis must be carried by facts measured on Davis.** Explicitly **not** adopted: any "effect < 1 SD ⇒ no adjective" rule, for N1's double-counting reason |
| **N4** | **Direction stated as the self-serving one it is.** This ruling **restores directional adjectives to ~~12~~ 14 of Davis's 18 primary tests** (14 flagged → ~~2~~ **0**) *(corrected in 8d, P2; this changelog row was missed by that correction and is fixed in revision 8e, Q1 — see the admission there)*, including `davis/colddrug M3_mlp` vs `C1b` +0.121329 and `davis/coldtarget M1_deepdta` vs `C1b` −0.111219, and it was decided by the agent whose revision-8b wording created the problem | Recorded in § 10.3a item 5 rather than left for a reader to notice. What keeps it honest: the withdrawn transport is refuted by arithmetic, not preference; the restored claims move onto Davis-measured constraints rather than out of constraint; both multiples stay in `stats.csv` so a reader can apply the SD form and disagree |
| **N5** | **§ 10.3a item 6: the choice is published in the Methods, with its counterfactuals** — which transport was chosen (none, outside the measured cell), that the alternatives existed, and that they would have flagged ~~**14 of 18** (SD) vs **2 of 18** (fraction-of-mean)~~ — **corrected and completed in revision 8e (Q1–Q2); this row was missed by 8d's correction** — **on Davis: 14 of 18** (SD at the measured ratio 3.700510 ×), **15 of 18** (SD at the literal 4 ×), **10 of 18** (fraction-of-mean), **2 of 18** (untransported — the convention the figure "2" actually belongs to); and **19 of 36** overall under the superseded implementation (14 Davis + 5 KIBA) | A threshold that decides which rows carry adjectives is a researcher degree of freedom. The only defence is visibility and re-derivability |

**What revision 8c does not change.** No estimate, no interval, no Holm or BH decision, no split, no metric, no A5 number, no R6 figure. It changes **which rows may carry a directional adjective**, and it changes it in the permissive direction on Davis — see N4.

### Revision 8b — 2026-12-16 (`experiment-designer`) — the study *does* possess the instrument I said it lacked; the measurement is published, and its use is constrained

> **Second correction against myself in two days, and the same shape as the first.** Revision 8a struck a claim of mine that argued from determinism. Revision 8b strikes the claim I replaced it with: that **"no two runs in this study share a configuration"**, so run-to-run variation was unmeasurable and the Methods had to say "unknown". Four complete repeats of published `kiba/random` cells were on disk when I wrote that — outside `runs/`, in an archive whose existence I knew about and whose contents I did not enumerate. I checked the two cases I happened to have in mind (the R6 pair; the superseded `kiba/colddrug` runs) and generalised from them to a universal negative about the artefacts. That is not a clerical slip: **a negative claim about a corpus requires an enumeration of the corpus**, and I asserted one without it. Operating rule 3 is amended accordingly (§ 12), and so is my own standing: the auditor, not I, is the one who enumerates.

| # | Change | Decision and basis |
|---|---|---|
| **L1** | **§ 9.6's "unknown" amendment and § 10.2 item 10's "no two runs share a configuration" are struck (not deleted) and replaced by the measurement.** The four repeats differ from their published counterparts in exactly two `config.json` keys (`git`, `run_id`), with nothing in the training path changed between the commits; measured test-MSE movements **+0.007154, −0.003681, +0.012517, +0.004536**, best epochs 122→98 / 100→79 / 138→85 / 106→89. **Published as the study's measured bound** per the researcher's decision of 2026-12-16 (`profile.md` item 3) | Audit 6 C3, verified key by key against the artefacts; `rerun-archive-kiba-colddrug-M1-deepdta/PROVENANCE.md` as the primary record. What survives from item 10 is only its narrow part: **the R6 pair still licenses no magnitude**, because it still confounds the stopping rule with the trajectory. The magnitude now comes from pairs that hold the configuration fixed |
| **L2** | **New § 10.3: the measurement's protocol.** The word "bound" is pinned to **"movement *reaches* 0.0125 test MSE"** — a *demonstrated lower bound on the magnitude*, never an upper one, because four observations can show a magnitude is attained and cannot cap it. Forbidden outright: a mean of the four, an SD, a standard error, a CI, any "±", any `√n` reduction for the five-fold cell means, and any extrapolation to Davis, the cold regimes, `M3_mlp`, the RF or the analytic references | n = 4 pairs, one dataset, one regime, two architectures, two folds, **zero design**. The transportable forms are the two scale-free ones (**≈ 7 % of the cell mean**, **≈ 4 × the printed fold-to-fold SD**), because § 7.2.1 forbids carrying an MSE across datasets |
| **L3** | **§ 10.3 item 4 — the reading limit now binds the 36 primary tests, superseding § 10.2 item 6's R6-only version.** The § 7.1 bootstrap resamples **evaluation units** and is blind to training-run variability, so the published intervals carry one source of uncertainty and not the other. `results-analyst` must print every primary effect **as a multiple of the measured movement** and flag every test below **3×**; flagged tests keep their numbers and lose their adjectives. Candidates visible today: `kiba/coldtarget` M2 vs `C2` (+0.025309, BH-only), M1 vs `C1b` (−0.021796), M2 vs `C1b` (+0.022428) | Zero GPU, zero new instrument — it is arithmetic over `stats.csv`. This is the consequence the researcher's decision makes unavoidable ("no comparison anywhere in the paper may rest on a difference of this order") and it is stated uniformly for our own comparisons **and** for any comparison against § 11.1 |
| **L4** | **§ 10.3 item 5 — the selection asymmetry is disclosed with the measurement, and the bound is one-sided in practice.** Required: which run was kept (the original sweep), that **provenance and not value decided** and was fixed before any number was compared, the 4-of-4 validation asymmetry, **and its weight quantified** — four pairs falling the same way has probability 1/8 two-sided under a no-difference null, which is *arithmetic, not evidence of integrity*: consistent with chance and equally consistent with mild favourable selection, and the data cannot separate them. Consequence: *"the published figures may be optimistic by up to the measured amount"*, **never a symmetric ± whisker**. Plus a **required zero-GPU sensitivity**: recompute the two affected cell means with **all four** repeats substituted (a complete, pre-specified swap, never a per-run choice) and report the movement | The asymmetry is a fact the reader is entitled to and the one thing that could make the bound self-serving. Quantifying its weight is the only way to avoid both overclaiming integrity and conceding bias we have no evidence for |
| **L5** | **§ 10.3 items 6–7: the aborted shells are named in the paper's run census (not in any results table), and Table 12's "duplicate (cell, fold) runs: 0" is re-scoped to `runs/`.** Two archived shells and three in `runs/`, none holding a `config.json` or `metrics.json`, measure nothing — but the release's directory count must reconcile, and as printed the integrity line is **a check that cannot fail on the thing a reader takes it to cover** | Audit 6 C3 (d) and minor 7. Same defect class as the vacuous trial census in `checkpoint-1.md`: a true statement whose scope is narrower than its reading |
| **L6** | **§ 8.4.2's "`ν` and `δ` remain meaningful" is scoped, resolving audit 6 M3 in favour of J4.** Conditions 1/3/4/5/6 → components still printed with a flag (the cell is publishable). **Condition 2 by majority-quarantine → the components are withheld too, not only the share**; the row prints `not computable (A5 COLD arm majority-quarantined, k of n folds)`. **This removes three published numbers** (`davis/C1/M3_mlp`'s `ν` +0.359474, `δ` +0.063263, `T_E` +0.422737) **and adds none** | `ν`'s numerator contains `mse_cold_E`, which G5 **withholds from the main table** for a majority-quarantined cell. Publishing a difference built on a mean we refuse to publish lets the withheld quantity re-enter through the A5 table — the side door clause (a) exists to close. No conclusion depends on it: `davis/C1` is the marginal `n_units = 42` cell and the decomposition claim rests on KIBA (§ 8.4, § 8.2.4) |
| **L7** | **§ 12 operating rule 3 amended after failing on its first outing** (two further instances in the next audit): the cross-clause read-back is now owned by **`experiment-auditor`, not the clause's author**, and **any clause asserting a negative about the artefacts must cite the enumeration that establishes it** or be written as "I did not find", not "there is none" | Four of the five instances were invisible to me while I was writing the contradicting clause, because the presupposition was mine. The named root cause: this document states most rules twice, as a clause and as a worked example, and **the examples age faster than the clauses** |

**What revision 8b does not change.** No split, no fold, no metric, no member of the primary family, no α, no R6 figure, and no main-table mean. It removes three A5 components (L6), adds one required sensitivity and one required per-test multiple (L3, L4), and replaces a mandated Methods sentence that was false (L1).

### Revision 8a — 2026-12-15 (`experiment-designer`) — one leg of revision 8's own admissibility argument was measured FALSE; struck and replaced

> **A correction against myself, and it is the right kind of defect to find.** Revision 8 (J1) justified re-running the R6 block partly by claiming the change was *weakly dominant in convergence*: the patience-stopped trajectory being a prefix of the fixed-budget one, the selected checkpoint's validation MSE could "only be equal or lower". The coordinator executed the four runs and measured the opposite on one of them, then established the cause rather than guessing at it. **The claim is false, and it was false when I wrote it** — not falsified by new behaviour. Its premise (one seed ⇒ one trajectory) contradicts a clause **this document already contained**: § 9.6 says `cudnn.benchmark = True` makes runs non-bit-wise reproducible. I argued from determinism in § 10.2 while disclaiming determinism in § 9.6, five revisions apart, which is the same class of defect as A3-C3 (§ 8.4.1 vs § 8.2.3) and G5-vs-condition-2 (J2): **two clauses written at different times, never read against each other.** Three for three now; § 12 should grow a cross-clause read-back step before any further revision is called final.

| # | Change | Decision and basis |
|---|---|---|
| **K1** | **§ 10.2 item 5's dominance leg is struck through (not deleted) and replaced by a parameter-free argument.** The replacement: the new rule has **no free parameter** — `max_epochs = 150` is the value § 6.4 fixed for every setting on 2026-12-08, and the checkpoint rule is unchanged — so there is no quantity a reader could suspect of having been chosen to suit a number. **The other three legs are untouched and are stated as untouched:** the trigger is still mechanical (`best_epoch` 23 of 38, loss still falling — a within-run fact needing no cross-run comparison), the rule was still applied class-wide to all four runs, and it still touches nothing pre-registered. The ruling therefore survives the loss of its weakest leg, and the replacement is **stronger** because it is a property of the rule rather than of the hardware | Measured: `davis/M1_deepdta` best **validation** MSE 0.225388 → 0.233038 on the longer budget, which a prefix relation makes impossible. Cause established by the coordinator from the artefacts and the code, not inferred: the two invocations diverge at **epoch 1** (`train_mse_first` 2.674657 vs 1.9835); the `src/train.py` diff between `88be1fd` and HEAD only refactors budget resolution and adds the regime guard (no new RNG draw, no change to seeding, batching or the model), `src/calibrate_r6.py` changed no seed, split, fold or batch logic, and `src/train.py:686` already records `cudnn.benchmark = True` as the reason. **Two invocations of one cell are not one trajectory, so no prefix argument can be made about them at all** |
| **K2** | **§ 10.2 item 6 rewritten from a prediction to a measurement.** Measured: **three of four better, one worse on validation *and* test** (`davis/M1_deepdta` 0.242675 → 0.255850). The predicted direction ("better, closer to the literature regime, which flatters us") held for three of four and **may not be printed as a property of the change**. Two findings are added rather than buried: `davis/M1_deepdta` going backwards on a longer budget says its validation curve is noisy and its checkpoint unstable; and the run-to-run movement (0.0132 test MSE) is of the same order as the distances a reader would read between our figures and the published ones, so **the R6 table licenses a statement about the regime and none about a ranking, a margin or a third decimal** | The four re-runs. The vindication is also recorded: KIBA GraphDTA 23/38 → **146/150**, test MSE 0.591461 → **0.279019**, landing in the same regime as the other three — which is what the ruling was for |
| **K3** | **§ 10.2 item 9 (new): the superseded and published rows stay side by side as *provenance*, and the caption must say they are not a comparison.** They differ in **two** factors at once (stopping rule *and* trajectory realisation) at **n = 1 per condition**, so no difference between a superseded and a published figure may be attributed to the stopping rule. Exact required caption given in item 9 | Revision 8 required both sets printed, for honest reporting. That requirement is right and is kept; what was missing is the *status* of the pair. A reader meeting two rows of one cell will read an ablation unless told otherwise, and this is not one |
| **K4** | **§ 9.6's determinism bullet amended, and § 10.2 item 10 (new) rules that no further disclosure is needed beyond it.** The clause is correct in kind and needs no replacement; two things are added, both weakening our position: its second half (*"neural runs are reproducible to within fold-level noise"*) was an **assertion** and is **not measurable from anything on disk, because no two runs in this study share a configuration** — the R6 pair differs in stopping rule, the superseded `kiba/colddrug M1_deepdta` runs differ in `n_filters` — so the Methods must say the magnitude is **unknown**; and the clean measured instance is the **epoch-1 divergence**, not the 0.0132 test-MSE gap, which confounds nondeterminism with the budget change | A correction to the brief's own framing, in the direction that costs us: the headline pair is *not* evidence of nondeterminism alone. **No claim may be extracted from the pair, and nothing is re-run to make it comparable** — R6 is fixed at four runs by the researcher, and a deterministic re-run would itself be a protocol change made after seeing a result. § 4.3's trimmed 3-extra-seeds footnote is named as the instrument that *would* measure it; reinstating it is the researcher's call and is not required by this ruling |

**What revision 8a does not change.** The R6 ruling itself (fixed 150-epoch budget, early stopping disabled, publishers' splits and untuned centres, four runs, both sets printed) stands. J2, J3, J4, J5 and J6 of revision 8 are untouched — none of them argued from determinism. No main-table number, no primary test, no α.

### Revision 8 — 2026-12-14 (`experiment-designer`) — rulings taken **after** the grid was read: what R6 has to be, and what "quarantined" means inside § 8.4.2

> **Admissibility rule I am holding myself to in this revision.** Every change below was decided *after* the completed grid, `reports/results-audit.md` (round 5) and `reports/results-analysis.md` (rewritten for the corrected grid) had been read. Three of the six are therefore protocol changes made with results in view, which is the thing this document spends revisions 5 and 6 forbidding. Each one is therefore stated with four things attached, and a change that cannot answer all four is not admissible however sensible it looks: **(a)** what triggered it; **(b)** whether that trigger is outcome-dependent (the value of a number) or mechanical (a diagnostic fixed in advance, such as epochs run, best epoch, a sign, a fold count); **(c)** whether it is applied to **every** member of its class or only to the member that failed; **(d)** the direction in which it can move a published number. The three substantive changes (J1, J2, J3) are triggered by mechanical diagnostics, applied class-wide, and two of them can only *remove* or *add* numbers in a direction stated below. Nothing here touches the § 7.3.1 primary family, α, the primary metric, the splits, or any of the 36 primary tests.

| # | Change | Decision and basis |
|---|---|---|
| **J1** | **The R6 comparability block is re-specified and must be re-run for all four cells (§ 10 risk R6 rewritten, new § 10.2, § 12 step 10 rewritten).** R6 runs keep the publishers' split files and the publishers' untuned hyperparameter centres, and are now trained on a **fixed budget of `max_epochs = 150` with validation-based early stopping disabled** (`min_epochs`/patience inoperative), retaining the best-validation checkpoint exactly as before. Both the existing patience-stopped figures and the new fixed-budget figures are printed. **Neither of the two options I was offered is adopted:** substituting our HPO-selected configuration is refused (it imports hyperparameters selected on validation pairs that *overlap the published test fold*, § 10.2 item 2 — a selection leak into the only row the paper calls comparable), and "keep it and state it cannot discriminate" is refused as a final answer (it leaves risk R6 undischarged in the one cell where § 11.2 shows we have no retrieved literature value either). | **(a)** trigger: KIBA `M2_graphdta` selected best epoch 23 of 38 with the training loss still falling, against 94–121 epochs (best 79–106) for the same architecture on our own KIBA random folds. **(b)** mechanical: epochs run, best epoch, `train_mse_still_falling` — the same diagnostic class § 6.5 declared ("if a cell still stops at the floor with its training loss descending, the diagnostic flags of § 8.4 catch it"), not the value 0.5915. **(c)** applied to **all four** R6 runs including the three that converged and whose current numbers flatter us. **(d)** ~~it is **weakly dominant in convergence**: with the same best-on-validation selection rule and a strictly longer trajectory, the selected checkpoint's validation MSE can only be equal or lower, so the change cannot be a device for stopping a run at a convenient place. The published R6 figures may move, most likely **toward** the literature regime, which is the direction that flatters our implementation~~ — **both halves of (d) are superseded by revision 8a: the dominance claim was measured FALSE (K1) and the predicted direction held for only three of four runs (K2).** Replaced by the parameter-free argument of § 10.2 item 5 and the measured direction table of § 10.2 item 6; both figure sets are printed so a reader can see exactly what the change bought |
| **J2** | **§ 8.4.2 condition 2 is reworded to say "majority-quarantined" where it said "quarantined", and is split into (a) parent cell, (b) A5 COLD arm's own cell, (c) criterion-2 flags.** `src/a5_control.py`'s reading ("the parent main-grid cold cell has **any** flagged fold") is **wrong and must be changed**: it is stricter than this document, and stricter in a way that contradicts G5. | Within revision 6, G5 *defines* the vocabulary: minority-flagged ⇒ "publishes the all-folds mean plus the flag count"; majority ⇒ "**no mean at all** — the cell is quarantined entirely". Condition 2 was written in the same revision and must be read with that definition. The substantive reason is in § 8.4.2 itself: condition 2 is the **cell-level** check that *there is a published collapse to decompose*, while the fold-level "is this arm a model?" protection is condition 1, measured per arm per fold **on `E(k)`** — the set each arm is scored on, which is the whole lesson of A3-C3. "Any flagged fold" would withhold the decomposition of a gap the main table publishes, and would do so on the basis of flags computed on a *different* set (the parent's validation folds) for runs that are in part *different runs* (on Davis the A5 COLD arm is retrained at `N*`). **Direction: the correction can only ever *add* `ν_share` rows, never remove one. It adds none today** — the only affected row, `davis/C1/M3_mlp`, stays suppressed by condition 1 (fold 2 floor ratio 1.102820) and by new clause (b) |
| **J3** | **§ 8.4.2 gains a sixth condition: the share is not reported where `δ < 0` at the point estimate** (`nu_share_suppressed_reason = "delta_negative_share_not_defined"`), with `ν`, `δ`, `T_E` and the raw ratio still printed in absolute units. `results-analyst`'s remedy for audit M2 is **upheld and written into the gate** rather than left as a reporting convention. | A ratio `ν/T_E > 1` with a negative remainder is not a share of anything; § 8.2.2 already prescribes exactly this remedy ("otherwise report `ν` and `δ` in absolute units and no ratio") for the neighbouring case, so this is the design's own remedy applied to a case the five conditions failed to enumerate. **(b)** the trigger is a **sign**, not a magnitude. **(c)** evaluated on all 16 pooled rows, not the two where it bites. **(d)** it **removes** two published numbers (`davis/C2/C1b_rf_ecfp_aac` 1.0319, `kiba/C1/M3_mlp` 1.0244) and adds none. It is a condition and not a convention because the gate is the single place where the share's definedness is adjudicated and the only place that emits a machine-checkable suppression reason; a convention lives in prose and is lost at the next re-aggregation. The analyst's weaker companion flag (δ's BCa interval contains 0 ⇒ publish **with** a note) is kept as a **reporting requirement, not a condition**, and the asymmetry is deliberate: a point ratio above 1 is *undefined as a share*, whereas an interval touching 0 is *uncertainty about the complement* — the first is an arithmetic fact, the second a statistical one |
| **J4** | **§ 8.4.1's required-response item 3 is harmonised with G5**: a **majority-quarantined** cell is excluded from every A5 decomposition; a minority-flagged cell is not excluded but carries its flag sentence into every A5 caption. | Item 3 was written in revision 4, when "flagged" and "deleted" were the same thing, and G5 (revision 6) split them without rewriting it. Read literally against G5 it contradicted condition 2 — which is precisely the disagreement the fifth audit and the analyst both reported. One vocabulary, one rule |
| **J5** | **§ 7.3.3's secondary control family is confirmed as pre-registered and pinned to MSE.** The 36 comparisons (`M1/M2/M3` vs `C1a_rf_ecfp`, 18; vs `C3_target_only`, 18) are exactly the family enumerated in revision 5 (F4, 2026-12-08), before any grid run. Running them on 2026-12-14 rather than in the first analysis is a **late execution of a pre-registered family, not a post-hoc family** — but three things must be disclosed in the Methods, listed in § 7.3.3 | Pre-registration is about when *membership* was fixed, not when the arithmetic was done. Membership was fixed by an explicit generating rule, all 36 were computed together, none was added or dropped, and the result **contradicts** the literature claim the paper leans on (§ 4 of `results-analysis.md`) — which is evidence against selection rather than for it. The metric is pinned to MSE for the same reason § 7.3.1 pins it: an unpinned metric turns 36 comparisons into 144 |
| **J6** | **§ 11.4 rewritten.** The claim "Lacuna's curated benchmark graph contains no Davis/KIBA drug–target-affinity cohort" is **no longer true** and is replaced by what was verified on 2026-12-14 (re-verified independently by me, not taken from the analyst's report). The *consequence* — no Lacuna number may be printed as a comparison row — is unchanged, and now rests on protocol mismatch rather than on absence | § 11.2 and § 11.3 item 2 are untouched: the original tables must still be read by `citation-verifier` |

**What J1–J6 do not change.** No split, no fold, no metric definition, no member of the § 7.3.1 primary family, no α structure, no effect-size convention, and no number in the main table. J1 changes the four R6 figures (a calibration row that carries no p-value and consumes no α); J3 removes two `ν_share` values; J2 and J4 change no published number today.

### Revision 7 — 2026-12-11 (`experiment-designer`) — two launch blockers, both found by *running* rather than reading

| # | Change | Decision and basis |
|---|---|---|
| H1 | **§ 8.4.1 scope table now lists the § 8.3 analytic references (`Z1_constant`, `Z2_nn_copy`) as exempt from BOTH criteria**, with the reason stated, and spells out that this is **a different exemption from WARM's**: WARM is exempt from criterion 1 only (wrong *set*), the analytic references from both (no *training*). `floor_ratio_val` is published for them as a diagnostic and the RM-8 warning keeps printing. | The text described only WARM's exemption while the code had to handle a second case. Measured on the first real slice: `Z1` **is** the constant predictor, so `val_mse == const_val` exactly and the 1 % margin put all five folds on the failing side; with the cell-level rule (A3-C2) the `Z1` row **disappeared from `main_table.csv`** — i.e. the gate deleted the reference line that § 8.3 and § 11.0 require beside every MSE. Implemented in `f37e46a`; this entry makes the text match it |
| H2 | **§ 12 gains step 0, "Phase 0 — the launch rehearsal"** (`git status --porcelain` → nothing; `tests\run_checks.py`; `run_all.py --progress`; `run_all.py --blocks … --dry-run` → a plan, not an `ABORT`), plus two binding operating rules: **never combine a block that writes a Git-tracked artefact with a training block in one command**, and **the runner does not commit, by design**. | Four audit rounds inspected the code; none inspected the run procedure. The first real launch died after 45 s on exactly that gap: a block dirtied the tree and the § 9.6 gate — checked by `train.run_one` **per run** — then blocked everything after it, mid-batch. An automatic commit would fabricate a code revision nobody reviewed, which is why the friction stays with the operator |
| H3 | **§ 6.5 records the floor's measured behaviour**: all five `davis/coldtarget/M3_mlp` folds stopped at **exactly epoch 30** with best epochs **5–14**, so for cheap models under a hard cold split the floor — not patience — ends the run. Conservative, cheap, and now stated rather than left to inference. | First real slice |

**Context for the first real numbers (no design change required).** `M3_mlp davis/coldtarget` → `mse 0.617017 ± 0.050202` against a constant-predictor floor of **0.801365** (a 23 % improvement, comfortably clear of § 8.4.1's 1 % margin) and a noise ceiling of 0.032210; `ci 0.755015`. `Z1_constant` returned `mse 0.801365`, **identical** to the floor column — a free consistency check that passed. The § 7.1 primary comparison produced `ΔMSE = −0.184206`, BCa 95 % `[−0.247561, −0.141270]`, excluding zero, with **`n_units = 379`** rather than 442 — confirming on production data that the A3-C1 fix resamples the deduplicated `target_group`, not the raw ID.

### Revision 6 — 2026-12-09 (`experiment-designer`) — the quarantine gate and the A5 gate were fighting each other; resolved in favour of "judge each arm on the set it is scored on"

> **A3-C3 was my defect, in both halves.** § 8.2.3 (revision 2) deliberately gives the A5 WARM arm a **cold** validation set so that model selection is identical across arms, and § 8.4.1 (revision 4) then tested "did this model learn anything?" **on that same cold set**. The two clauses were written five revisions apart and never read against each other. Measured consequence on the real `_VERIFY` runs: WARM is quarantined for `best_val = 1.1356` vs a cold-validation floor of 0.8426, while **the same checkpoint beats its floor by 46 % on `E(k)`, the set it is actually evaluated on** (0.5937 vs 1.0902). Since § 8.4.2 condition 2 required all three arms to pass § 8.4.1, `ν_share` was **structurally unreportable exactly when the cold regime is hard** — i.e. in the only situation that makes A5 worth running. The control this document calls its "main originality hook" was silently dead, and it failed quietly instead of loudly.

| # | Change | Decision and basis |
|---|---|---|
| G1 | **§ 8.4.1 is split into criterion 1 (validation floor) and criterion 2 (`best_epoch == 1` ∧ training loss still falling), and the A5 WARM arm is exempt from criterion 1 only.** Each A5 arm's "is it a model?" test is § 8.4.2 condition 1, **on `E(k)`**. Criterion 2 continues to apply to every arm, because it does not depend on any distributional match. | The principle behind criterion 1 is "a model must beat the mean on a held-out set **drawn from the distribution it is judged on**". § 8.2.3 breaks that match for WARM *on purpose*; the test is therefore invalid for WARM by construction, and valid for COLD (cold val, cold eval) and FULL (its own regime, and `E(k)`'s entities are in its training set). The auditor's narrow diagnosis is adopted exactly |
| G2 | **§ 8.4.2 condition 2 rewritten**: from *"all three arms pass § 8.4.1"* to *"the parent main-grid **cold** cell for this (dataset, setting) is not quarantined, and no arm is flagged by criterion 2"*. | This keeps a genuine training-failure precondition — the decomposition is meaningless if the cold model is not a model — but applies it where § 8.4.1 is valid: the main-grid cold cell has both a cold validation fold and a cold test fold |
| G3 | **The COLD-arm suppression is preserved and is now the only thing suppressing the measured case** (1.1684 vs floor 1.0902 on `E(k)` ⇒ condition 1 fails). | This is the finding § 8.4.2 exists to protect; the fix narrows the gate to WARM and does not weaken it |
| G4 | **§ 8.4.1 gains a declared relative margin: a model must beat its floor by ≥ 1 %** (`quarantine_margin_frac = 0.01` in `config.yaml`), and the raw ratio `val_mse / const_val` is printed per run. | The bare strict inequality was verified to flip on the fourth decimal (0.79999 survives, 0.80001 is quarantined) on splits whose whole point is that models sit *near* the floor. The margin makes it **harder**, not easier, to count as a model — the safe direction |
| G5 | **§ 8.4.1's publishable unit is the cell, and the mean is never taken over surviving folds.** Flags are computed per fold; a cell with any flagged fold publishes its **all-folds** mean plus the flagged count; a cell with a **majority** of folds flagged publishes no mean at all. | Measured: averaging survivors turned an honest five-fold mean of 0.6600 into a published 0.5000 — a **24 % optimistic bias** from filtering on an outcome-correlated criterion. Confirms the coordinator's instruction and makes it concrete |
| G6 | **§ 8.4.2 gains a fifth condition: `n_units ≥ 30`**, and **percentile intervals never license the gate**. `t_e_gate` must return `passes = False` with `reason = "bca_unavailable_percentile_only"` when BCa is unavailable (closes A3-M3). Percentile is printed *alongside* BCa for every row with `n_units < 30`. | Auditor's explicit judgement 1, adopted: BCa's corrections are first-order asymptotic in the number of independent units, the working floor for a cluster bootstrap is 30–50, and at `n_units = 14` the correction moved **both** interval ends by ≈ 0.04–0.08 on an estimate of 0.66 (~10 %) — a guess, not a refinement. Measured: a Davis cold-drug resample contains a median of **9 distinct** clusters |
| G7 | **The gate's `n_units` is counted on the fold-POOLED bootstrap, as § 7.1 already prescribes — and the pooled counts were measured, which changed my first ruling.** Measured units in `E(k)`: KIBA C1 408/407/405 → **1,220**; KIBA C2 46/45/45 → **136**; Davis C2 74/76/76 → **226**; Davis C1 14/14/14 → **42**. Pooling is valid because the units are **disjoint across the three folds** (verified: `sum == pooled` for all four controls). So **all four controls clear the 30 floor**, with Davis C1 in the marginal 30–50 band (both intervals printed, exploratory language). **Per-fold intervals are gate-ineligible for every control.** | My first ruling in this revision declared the whole Davis A5 descriptive on the auditor's `n_units = 14`. That figure is correct **per fold** and his judgement on it stands — but the inference *level* was mine to specify and § 7.1 had already specified pooling. I measured rather than assumed; three of four rows changed. Recorded as a correction inside this revision, not applied silently |

**Budget note (no decision taken here):** the auditor refused to generalise the `0.245` epoch-fraction constant from one cell (the real *random* cell consumed **94 %** of its epoch budget vs 42–46 % for cold cells, and 14 of 42 HPO cells are random), estimating **≈ 29–31 h** rather than 25.82. § 9 is **not** updated in this revision: `ml-engineer` is measuring one random HPO cell, and § 9.0.5 will be rewritten from a per-regime fraction when that number exists. **No overrun is treated as approved** (§ 13 item 14 still open).

### Revision 5 — 2026-12-08 (`experiment-designer`) — the pre-registered test family is pinned, before any grid run exists

> **Why this is urgent rather than tidy.** `results-analyst` finished `src/stats.py`, implemented § 7, and then stopped: § 7.3 declared a family of "36 pre-registered tests" without saying which control each model is tested against, and named "C1" without choosing between `C1a_rf_ecfp` and `C1b_rf_ecfp_aac`. He made both explicit parameters with documented defaults and refused to treat the family as pre-registered until the designer confirmed them, writing that *the essence of § 7.3 is that the family was declared before the runs, so the implementer must not settle it after the fact.* **That refusal was correct and is recorded here as such.** A family resolved after seeing code — still worse, after seeing results — is not a pre-registered family, it is a selection. It is pinned below while the grid has not been run.

| # | Change | Decision and basis |
|---|---|---|
| F1 | **§ 7.3 rewritten: the 36 primary tests are enumerated by an explicit generating rule.** 2 datasets × 3 regimes × 3 models × 2 controls = 36, **on MSE only**. | The count is unchanged, so the α structure approved on 2026-12-05 is untouched. Fixing the primary metric to MSE closes a second hole: with 4 metrics the family would have been 144 tests |
| F2 | **`C1` is pinned to `C1b_rf_ecfp_aac`.** | `C1a` sees no target information, so it is informationally identical to `C2_ligand_only`; testing against it would spend α twice on one hypothesis. `C1b` has exactly `M3`'s inputs, making the comparison a clean learner swap. This is the reasoning the researcher approved in § 13 item 4 and the binding already used by A5 (`configs/a5.json → settings_map`). `C1a` stays in the grid as the **secondary**, #39-analogous row |
| F3 | **The "matched single-view control" is pinned to `C2_ligand_only` for all three models in all six cells**; `C3_target_only` becomes a pre-registered **secondary**. | The shortcut the literature documents for these benchmarks is the ligand/drug-identity one (#53, #55, Atas Guvenilir & Doğan's `only-ecfp4`). A regime-dependent control would be one step from a result-dependent one and unverifiable by a reader. `C3` remains load-bearing descriptively (§ 8.1 A3; § 13 item 7) |
| F4 | **§ 7.3.3 (new): the complete primary/secondary table**, with the rule that no test outside it may carry a p-value. | Closes the gap through which "secondary" analyses drift into significance claims |
| F5 | **§ 7.2.1 (new): cross-dataset pooling of MSE is now forbidden outright**, not "a sensitivity analysis only"; three scale-free poolings are permitted instead (rank metrics, a sign test over the 10 fold signs, within-fold ratios). `src/stats.py` must expose only those three and **no** generic pooling helper. | `results-analyst` refused to write the convenience function; **upheld and tightened**. Davis pKd (5.000–10.796) and KIBA score (0.0–17.200) are different units: a pooled MSE is not a weak estimate, it is not an estimate |
| F6 | **§ 7.2.2 (new): the critical-difference diagram is a required deliverable**, drawn in § 12 step 11 and placed in the **supplement** (not among the three figures locked by `profile.md`). | The inputs are already computed; Friedman/Nemenyi is designated a descriptive ranking aid, which belongs in a supplement, but a reviewer who sees the test will look for the diagram |
| F7 | **Cohen's d: `d_pooled` is published**, `d_z_paired` goes to the supplement — **and § 7.4's "for comparability with #39" justification is withdrawn**, because #39 does not state its convention. Any reference to its 1.31 / 4.56 is qualitative only. | `d_z` is inflated by the pairing; `d_pooled` is the conservative choice and the one an uninformed reader assumes |
| F8 | **§ 7.4.1 (new): three implementation facts to disclose** — blocked-jackknife BCa for the random regime (affects the acceleration constant only; `accel_method` records it), percentile intervals for τ, and the numerically verified `p = 0.0625` Wilcoxon floor. | Reported by `results-analyst`; no decision needed, but each is a place a reader could assume something stronger than was computed |

### Revision 4 — 2026-12-08 (`experiment-designer`) — the HPO trial budget, the early-stopping rule, and the budget re-estimated from measured per-epoch times

> **Headline correction, and it goes against the premise I was given.** I was asked to re-estimate § 9 on the grounds that *"the heaviest real cell took 132 s instead of the 18 min estimated — an 8× difference, so the 25 h ceiling that forced the five trims may not bind at all."* **The measured data do not support that, and the opposite is true.** `results/parallel_calibration.json` and `runs/kiba_coldtarget_f0_M2_graphdta_…_MEASURE/train_log.csv` give **`seconds_per_epoch = 8.26`** (steady state 7.91–8.08 s; first epoch 12.48 s with warm-up) over **16 epochs**. The cell was not fast — **it died early**: early stopping fired at epoch 16 because epoch 1 was a spurious validation minimum (val 0.6687, then 0.78–2.32 for fifteen consecutive epochs). At the protocol's own epoch budget the same cell costs `150 × 8.0 s ≈ 20.0 min`, i.e. § 9.1's 18 min estimate was **slightly optimistic, not 8× conservative**. The 8× is an artefact of a failed run, and **no GPU hours can be harvested from it.** Worse, both fixes demanded below (longer trials, and a run that actually trains) *increase* epochs consumed, so the budget rises. Full arithmetic in § 9.0.

| # | Change | Why / source |
|---|---|---|
| E1 | **§ 9.0 (new): the per-epoch calibration, and the refutation above.** The § 9.1 per-run estimates are *validated* where measurement exists: KIBA M2 20.0 vs 18 min estimated (+11 %), KIBA M3 3.3 vs 3 min (+10 %). Davis (all settings) and KIBA M1 are **unmeasured**; they are marked as such and a 15-minute calibration is now a gate (§ 9.0.3). I decline to re-derive a total from unmeasured rates. | `results/parallel_calibration.json` (`seconds_per_epoch = 8.26`, `nvidia_smi_peak_util_pct = 73`); `train_log.csv` of the `_MEASURE` run; audit RM-7 |
| E2 | **§ 6.4 (new): the trial budget is raised to the final-run budget and pruning is introduced.** `epoch_fraction 0.25 → 1.0` (150 epochs), trial `patience 5 → 15`, plus an ASHA/successive-halving pruner with `min_resource = 30` epochs. Measured justification: the one real KIBA random cell reaches its optimum at **epoch 98**, so a 38-epoch trial ranks configurations on a quantity that is not the quantity the paper reports. The equal-budget guarantee of § 6 is **re-stated** (equal trials, equal degrees of freedom, equal *per-trial allowance*, equal pruning rule) because with pruning the *consumed* epochs legitimately differ per model. | audit RM-7; the 98-epoch measurement |
| E3 | **§ 6.5 (new): `min_epochs_before_early_stop = 30`, for trials *and* final runs.** This is a defect in the protocol I wrote, exposed by measurement: patience 15 counted from a **spurious epoch-1 minimum** terminated the GraphDTA cell at epoch 16 while its training MSE was still falling steeply (4.53 → 0.943) and had **not yet reached the constant-predictor floor (≈ 0.70) on the training set either**. That is an unconverged optimisation, not a cold-start finding, and the early-stopping rule manufactured it. | `train_log.csv` of the `_MEASURE` run, read epoch by epoch |
| E4 | **§ 9.3 trim 2 cancelled: `kiba_train_subsample 0.40 → 1.0`.** With full-length trials the subsample changes both the training-set size and the number of steps per epoch, so the selected optimum would belong to a different training-set size than the final run uses. | § 6.4; audit RM-7 |
| E5 | **§ 9.3 trims re-ranked by soundness bought per GPU hour** (§ 9.0.4), and the budget restated as **conditional on the § 9.0.3 calibration**: best current estimate **≈ 35 GPU h** at `B = 12`, **≈ 30 h** at `B = 8`, against the **25.8 h the researcher approved**. **Neither is approved; § 13 item 14 puts the choice to him.** | § 9.0 |
| E6 | **§ 8.4 gains three mandatory rows and a reporting gate** for the measured case "the model sits at the constant-predictor floor": a model that does not beat the constant predictor **on its own validation set** is reported as a **training failure**, not as a model, and § 8.4.1 defines the boundary between a training failure and an unlearnable task. | audit RM-8; measured: M3 cold-target val 0.5452 vs floor 0.7640; M2 cold-target best val 0.6687 at epoch 1 vs floor ≈ 0.70 |
| E7 | **§ 8.4.2 (new): `ν_share` is suppressed unless every arm beats the constant predictor on `E(k)`.** In the verification runs the COLD arm scored **1.1684 against a floor of 1.1032**, so the published `ν_share = 0.8696` was the difference between a model that fails to beat the mean and one that does — a training-failure artefact, not a novelty effect. The bootstrap-CI condition on `T_E` stands and still needs `src/stats.py`. | audit; § 8.2.2 |
| E8 | **`match_distinct_entities` deleted** from § 8.5.2 (and from `configs/a5.json`): it is an unimplemented duplicate of `match_train_pairs: "exact_by_extra_entities"`, which **is** implemented (`src/a5_control.py:294`). § 8.2.3, § 8.2.4 item 4 and R9(b) now name the key that exists. **`tolerance_pp` deleted — the coordinator's instruction is confirmed**: it is § 4.2's pair-fraction tolerance and A5 does no pair-fraction balancing. | audit RM-4 |

### Revision 3 — 2026-12-07 (`experiment-designer`) — two corrections to revision 2, both raised by `ml-engineer`'s actual run and **both decided against this document**

| # | Correction | Resolution |
|---|---|---|
| D1 | **The Davis C2 (cold-target) WARM capacities in § 8.2.4 were wrong.** `ml-engineer` could not reproduce 20,505 / 20,694 / 19,757 and reported 20,369 / 20,286 / 20,165 instead. **He is right; the error was mine.** The check script behind revision 2 built its degree map by zipping the keys of one `group_by(...).len()` call with the values of a *second*, independent call; `polars` does not guarantee a stable group order across calls, so the per-group degrees were scrambled. Davis C1 was immune (every drug degree is exactly 442) and KIBA was immune (17–20 % headroom), which is why 10 of the 12 fold-cells matched. The corrected derivation was re-run with a single `group_by` and now reproduces his numbers exactly, with an independent sanity bound: the 74 dropped groups of Davis C2 f0 must carry ≥ 74 × 68 = 5,032 pairs, so the capacity cannot exceed 20,536 − 5,032 = 20,504 … and with the real degrees it is 20,369. My 20,505 violated that bound by construction. | § 8.2.4 table and its consequences rewritten with **20,369 / 20,286 / 20,165** (deficit **+0.81 / +1.22 / +2.13 %**). All three Davis C2 folds now exceed `cold_arm_reuse_tolerance_frac = 0.005`, so **all 6 Davis fold-cells need a trained COLD arm**, not 4. Also corrects the KIBA capacities (94,924 / 94,880 / 94,883 and 96,689 / 97,164 / 96,695 — the *conclusion* "exact match, 0.00 % deficit" is unchanged, only the headroom figures). |
| D2 | **The Davis non-censored noise floor 0.08413 was computed by a different rule than § 2.5.2 states.** Applying § 2.5.2 literally to the non-censored subset gives **0.07124**; 0.08413 only appears if the cell means are taken from the *whole* dataset and then scored on the subset. **`ml-engineer` is right**, and the literal reading is also the only defensible one: a *lower bound on achievable MSE* must be the minimum over all constants a cell can emit, which is the subset's own cell mean. Taking means from outside the evaluated set both uses out-of-set information and **inflates** the "irreducible" quantity (0.08413 > 0.07124 always, since the subset mean is the minimiser). | § 2.5.2 now states explicitly that `ȳ_c` is **always** computed within the evaluated set `S`. **The reference ceiling for the Davis non-censored subset is 0.07124** and that is what the paper prints. 0.08413 is kept as a separate, differently-named diagnostic `MSE_floor^(full-opt)` for the A6 row only (our models *are* trained on the full dataset), explicitly labelled as **not a bound**. |

Budget consequence of D1: Davis matched-COLD arm goes from 16 to **24 runs** (18 GPU + 6 CPU) → A5 **5.8 GPU h** → total **≈ 25.8 GPU h** (+1.1 h, +4.5 % over the approved 24.7 h). § 9.2, § 9.4, § 9.5 and § 13 item 10 updated. Nothing else in revision 2 changed: `ml-engineer` reproduced every other number, 70 tests pass, all 18 `matching` flags are `true` on all 12 fold-cells, and `ν + δ − T_E < 1e-12`.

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
| C9 | **Budget revised 24.7 → ≈ 25.4 GPU hours** (+0.73 h, +3.0 %), entirely from the Davis matched-size cold arm of C3. **Not** pre-approved; § 13 item 10 states the zero-cost alternative. ⚠️ **Superseded by revision 3 item D1: the figure is ≈ 25.8 GPU hours (+1.1 h, +4.5 %).** | § 9.2, § 9.4 |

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
| **Matched-size / matched-diversity three-arm control** (§ 8.2, C1/C2) | Separates *entity novelty* from *less training data / fewer distinct entities*, with an exactly additive decomposition on a shared evaluation set. **No paper among the 94 in `literature.md` reports this control.** It is the single most likely reviewer objection to any "cold-start collapse" claim. Revision 2 states precisely what is matched, what is not, and on which dataset exact matching is provably impossible (§ 8.2.3–8.2.4) — a reviewer will test exactly that. |
| **Measured irreducible noise ceiling on Davis** (§ 2.5) | 1,224 input-identical cells carry > 1 label and 546 conflict (max spread 4.745 pKd), because the 15 `ABL1*` IDs share one byte-identical sequence. The resulting floor **0.0322** is ≈ 19 % of the best published Davis MSE: a fifth of the error the field competes over on Davis is unreachable for *any* sequence-and-SMILES model. **No paper among the 94 reports this**; #49 documents label conflicts qualitatively across benchmarks but not as a quantified ceiling on Davis/KIBA. |
| **Rank-stability across splits on the inherited Davis/KIBA benchmarks** (RQ5) | #57 (Chung et al. 2026, arXiv:2610.03456) established rank instability under distribution shift (τ = 0.79 / 0.39 / −0.55 / −0.64) but **explicitly refuses to use Davis and KIBA**, calling them kinase-focused and limiting (verified verbatim, `reports/contested-refs.md` § ج). Our study measures the same phenomenon on exactly the benchmarks on which the field's headline numbers were earned. |
| **ligand-only / target-only controls on standard Davis/KIBA** | #53 (Kanakala 2023) proves these are *the* diagnostic for dataset artefacts; Atas Guvenilir & Doğan (2023) ran them but on ChEMBL protein-family sets and mDavis, **not** on standard Davis/KIBA (`contested-refs.md` § ب.4). |
| **Full per-fold release + one run-id per published number** | Required by rule 2 of the system and by the Q1 checklist; also lets a later paper reuse the splits. |

**What this design will NOT claim:** it will not claim a quantitative leakage→inflation function (deliberately out of scope, `profile.md`), will not claim a new SOTA, and will not claim that "deep learning does not work for DTA" — only what the measured deltas, under matched budget and the C1/C2 confound control, support.

> **⚠️ Scope correction, revision 8g (2026-12-19): one of the three models did not survive its own calibration check.** `M2_graphdta` diverges from its published values by **6.29 ×** (Davis) and **10.55 ×** (KIBA) the run-to-run movement measured in § 10.3, while `M1_deepdta` lands **inside** that movement on both benchmarks. **GraphDTA is therefore demoted from a model under test to a re-implementation with a documented calibration divergence** (§ 11.5 S3): its numbers are printed in full, its 12 primary tests continue to consume α, and **no claim about GraphDTA-the-published-architecture rests on them.** The paper's central cold-drug reversal **survives intact and never depended on it** — it is carried by four Holm-rejected tests over `M1_deepdta` and `M3_mlp` on two independent benchmarks (§ 11.5 S5). Any statement in this section that reads as "three models were re-evaluated" must be read against § 11.5.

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
2. **Duplicate entities — group, do not collapse.** *(Rewritten in revision 2; this is the approved behaviour and it differs from what this item said in revision 1.)*
   Assign every drug an InChIKey-based `drug_group` and every target a `target_group` keyed on the byte-identical amino-acid sequence. **Record the groups, keep every pair, and use the group — never the raw ID — as the unit of every entity-level split and of every similarity computation.** Report the group counts.
   Measured (`data-card.md` § 6): Davis **68 drug IDs → 68 InChIKeys** but **442 target IDs → 379 distinct sequences** (18 groups cover 81 IDs; the largest group holds 15 byte-identical `ABL1*` sequences, `EGFR` 12, `KIT` 8, `FLT3` 7). KIBA is the mirror image: **2,111 drug IDs → 2,068 InChIKeys**, 229 targets all distinct.
   **Why grouping and not collapsing — the deviation is approved.** (a) Grouping is *required for correctness*: a `GroupKFold` on the raw target ID would place `ABL1(T315I)` in test while `ABL1` sits in training with a byte-identical sequence, so the "cold-target" condition would be violated for those entities while every ID-level assertion still passed. (b) Collapsing *entities* would force collapsing their pairs and move the pair count away from the published **30,056 / 118,254**, destroying the comparability to § 11 that the whole study rests on — and #39 (Agboola 2026) is the cautionary precedent: its own cleaning produced **25,772** Davis pairs, a different dataset from the one every published number was measured on. (c) Our collapsed-cell count is **25,772 exactly** (measured, § 2.5), i.e. the grouping reproduces #39's deduplicated Davis *without* adopting it as the training set — so we can cite #39's number and still report on the canonical benchmark.
   Consequence to state in Methods: **all cold splits are cold at the level of distinct molecules and distinct sequences, not merely distinct identifiers** — a stronger guarantee than ID-level splitting, and one that most published Davis cold-target evaluations do not make.
3. **Duplicate cells / label conflicts — record, do not median-collapse.** *(Rewritten in revision 2.)* A cell `(drug_group, target_group)` may carry more than one measurement because distinct IDs share one group. Record the number of such cells, how many are conflicting, and the spread. **Do not collapse by median**, for reason (b) above. Instead, (i) guarantee that all measurements of one cell land on the **same side of every split** (automatic, because splits are grouped on `drug_group` / `target_group`) and (ii) convert the conflict into an explicit performance ceiling, § 2.5. Measured (`data-card.md` § 6, and § 2.5 here): Davis **1,224** multi-measurement cells, **546 conflicting, max spread 4.745 pKd**; KIBA **473** cells, **288** conflicting, median spread 0.151, max 2.778. This is exactly the label-conflict pathology #49 (Schuh et al. 2026, `10.1039/d6sc01799a`) found across 50+ dataset configurations — here quantified on the two canonical benchmarks.
   **One exception that must be reported, not fixed:** the *random* split is at pair level, so the two measurements of a conflicting cell **can** fall on opposite sides of a random split. A sequence-based model then sees byte-identical input with two different labels across the train/test boundary. On Davis this affects at most the **5,508 pairs (18.3 %)** that sit in multi-measurement cells (measured, § 2.5); on KIBA **1,070 pairs (0.9 %)**. It is an inherent property of the published benchmark under random splitting, it is reported in Limitations with these numbers, and it is one more reason the random split flatters models.
4. **Censoring flag.** Add a boolean `is_censored` column for Davis (`pKd == 5`), used by the A4 analysis.
5. **Do NOT drop the censored mass.** Dropping it would make our MSE incomparable to every published number. (Atas Guvenilir & Doğan's *mDavis* does filter pKd = 5 — a legitimate but *different* dataset, and explicitly out of our locked scope.)

### 2.4 Verification items the curator must answer in writing

- **V1** — do the retrieved files reproduce 30,056 / 118,254 pairs and 68 × 442 / 2,111 × 229 entities exactly?
- **V2** — is the count of Davis pairs at pKd = 5 equal to **20,931**? (That figure is what the DeepGS source reports from Öztürk et al. 2018; confirming it on our copy is a cheap integrity check that we have the standard version.)
- **V3** — quote, from the DeepDTA paper's own text, the sentence describing the KIBA value transformation, and record it in the data card. We are currently relying on a third-party restatement.
- **V4** — license and redistribution terms for both releases.
- **V5** — sequence length distribution and SMILES length distribution (needed to fix the truncation lengths in § 3).

### 2.5 The irreducible label-noise ceiling (new in revision 2)

#### 2.5.1 Why a ceiling, and what it is a ceiling on

Every setting in § 3 is a function of the pair `(canonical SMILES, amino-acid sequence)` only. Within one cell `c = (drug_group, target_group)` **all pairs have byte-identical inputs**, so *every* model in this study is mathematically forced to emit one single prediction for them. If those pairs carry different labels, a part of the MSE can never be removed — not by a better architecture, not by more data, not by a perfect oracle of the given input space.

The quantity is therefore a **lower bound on achievable MSE** (equivalently an upper bound on performance) and it is not a modelling assumption: it is a property of the released files. On Davis it exists because the 15 `ABL1*` IDs, the 12 `EGFR` IDs etc. **really do bind differently, while the distributed sequences do not encode the mutation**.

#### 2.5.2 Definition (to be implemented verbatim)

For a set of evaluated pairs `S` (a test fold, or the whole dataset):

```
ȳ_c       = mean{ y_p : p ∈ S, cell(p) = c }           (the best constant any input-identical group can get)
MSE_floor(S) = (1/|S|) Σ_{p ∈ S} ( y_p − ȳ_{cell(p)} )²
```

**`ȳ_c` is computed within `S` — always, with no exception** (clarified in revision 3, item D1/D2). This is what makes `MSE_floor(S)` a *bound*: `ȳ_c` is by definition the constant that minimises the squared error of cell `c` **on the pairs being evaluated**, so no function of `(SMILES, sequence)` can score below `MSE_floor(S)` on `S`. Computing `ȳ_c` from a larger set (e.g. the whole dataset) and then scoring on a subset is a *different* quantity, it is **not** a lower bound (it is always ≥ the bound), and it imports information from outside the evaluated set. Where that other quantity is wanted — and it is wanted exactly once, for the A6 row, because our models are trained on the full dataset and then evaluated on the non-censored subset — it is computed and named separately:

```
MSE_floor^(full-opt)(S) = (1/|S|) Σ_{p ∈ S} ( y_p − ȳ'_{cell(p)} )²  ,  ȳ'_c = mean over the WHOLE dataset
```

`MSE_floor^(full-opt)` is the error a model would make if it emitted the dataset-optimal constant per cell but were graded only on `S`. It is a **reference, not a ceiling**, and must never be called "irreducible".

`MSE_floor` is the within-cell variance of the labels, pooled over `S`. Because every split is grouped on `drug_group`/`target_group`, a cell never straddles a cold fold, so for the cold regimes `ȳ_c` computed inside the test fold equals `ȳ_c` computed on the whole dataset. For the **random** split this is not true (§ 2.3 item 3), so for random folds the floor is reported **both** ways and the difference is the duplicate-input leakage term.

A ceiling for the Concordance Index follows from the same argument — input-identical pairs must receive identical predictions, hence contribute `ζ(0) = 0.5`:

```
CI_ceiling(S) = 1 − 0.5 · (number of comparable pairs (i,j) with cell(i) = cell(j)) / Z
```

#### 2.5.3 Measured values (local run, 2026-12-07 — not quoted from anywhere)

Unit = `(drug_group, target_group)`; labels as prepared in `data/processed/*_pairs.parquet`.

| Quantity | Davis | KIBA |
|---|---|---|
| Pairs | 30,056 | 118,254 |
| Distinct cells | **25,772** | **117,657** |
| Cells with > 1 measurement | 1,224 | 473 |
| …of which conflicting (spread > 0) | 546 | 288 |
| Max spread within a cell | **4.745 pKd** | 2.778 |
| Pairs sitting in multi-measurement cells | **5,508 (18.33 %)** | 1,070 (0.90 %) |
| **`MSE_floor` over all pairs** | **0.03223** | **0.00092** |
| `MSE_floor` restricted to pairs in multi-measurement cells | 0.1759 | 0.1020 |
| **`MSE_floor`, Davis non-censored subset (`pKd > 5`, n = 9,125)** — the reference ceiling for A6 | **0.07124** | n/a |
| `MSE_floor^(full-opt)` on the same subset — reference only, **not a bound** (§ 2.5.2) | 0.08413 | n/a |
| Floor as % of the constant-predictor MSE (§ 11.0) | 4.03 % | 0.13 % |

**Two statements this licenses, and they are publishable in their own right:**

1. On Davis the floor **0.0322** is **≈ 19 %** of the best Davis MSE in the frontier table of § 11.1 (HiF-DTA, 0.1654) and **≈ 12 %** of DeepDTA's 0.261. A fifth of the residual error that the field has been competing over on Davis is **not reducible by any sequence-and-SMILES model**. No paper in `literature.md` reports this.
2. The Davis cell count **25,772** is *exactly* #39's (Agboola 2026) deduplicated Davis pair count — independent corroboration that its cleaning is the same operation, and the bridge that lets us cite #39 while still reporting on the canonical 30,056.

KIBA's floor is negligible (0.13 % of the constant-predictor MSE); the ceiling argument is a **Davis** result. Say so — do not present it as a property of both benchmarks.

#### 2.5.4 Where it is reported

- Revision 3: `results/noise_ceiling.json` carries **both** quantities for the Davis non-censored subset, keyed `mse_floor` (0.07124, the published one) and `mse_floor_full_opt` (0.08413, A6 reference), with a `note` field naming which is which and both covered by unit tests. The A6 paragraph prints `MSE_floor = 0.07124` as the ceiling and may quote `MSE_floor^(full-opt)` only with its full name.
- A **`MSE_floor` column (or a horizontal reference line) in the main results table and in Figure 1**, next to the constant-predictor floor of § 11.0, per dataset × regime × fold. `ml-engineer` computes it in `src/metrics.py` from the test-fold labels alone (no model involved, no GPU, milliseconds).
- A **"Noise ceiling" paragraph in Results** that reports `MSE_floor`, `CI_ceiling`, and the *noise-adjusted* residual `MSE − MSE_floor` for the best setting per cell.
- A sentence in **Limitations** on the duplicate-input leakage of the random split (§ 2.3 item 3).
- Reproduction: the computation is 20 lines over `data/processed/*_pairs.parquet`; it must be added as `src/noise_ceiling.py` with its output written to `results/noise_ceiling.json`, so that the numbers in the table above are regenerated by a committed script rather than inherited from this document (system rule 2).

---

## 3. Settings under test (3 models + 3 controls = 6 settings; scope-locked)

All six are trained and evaluated under the **identical** split manifests, identical metric code, identical tuning budget (§ 6).

| # | Setting | Drug view | Target view | Reference |
|---|---|---|---|---|
| M1 | **DeepDTA** | CNN over label/one-hot-encoded SMILES characters | CNN over label-encoded amino-acid sequence | #1, `10.1093/bioinformatics/bty593` |
| M2 | **GraphDTA (GIN)** | GIN over the RDKit molecular graph (atoms = nodes, bonds = edges) | CNN over label-encoded sequence | #4, Nguyen et al. **2021**, `10.1093/bioinformatics/btaa921`, *Bioinformatics* 37:1140–1147 (CrossRef print year; revision 2 correction — this document previously said 2020, the advance-access year) |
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
  davis_a5-C1_k3.json         kiba_a5-C1_k3.json        (§ 8.2/8.5, A5 confound control)
  davis_a5-C2_k3.json         kiba_a5-C2_k3.json
  MANIFEST.sha256
```

> **Revision 2:** the A5 file names above replace `*_ctrl-C1_k3.json` / `*_ctrl-C2_k3.json`, whose construction was unsound (§ 8.2). The old files remain on disk marked `SUPERSEDED_BY` and the runner must refuse them (§ 8.5.4). The A5 manifests additionally store, per fold, three *arm* definitions rather than one split — see § 8.5.3.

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
| Data used | **fold 1 only**; objective = **validation** MSE of fold 1; the test subset is never touched during tuning. **Revision 4: the whole training subset — the 40 % KIBA subsample is cancelled (§ 6.4, E4).** |
| Trial cost cap | ~~25 % of the maximum epoch budget, early stopping patience 5; on KIBA, trials run on a fixed 40 % stratified subsample of the training subset~~ **Superseded by § 6.4 (revision 4): trials get the full 150-epoch budget with patience 15 and a 30-epoch floor, under an ASHA pruner. The old cap was measured to rank configurations on the wrong quantity.** |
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

### 6.4 The trial budget — raised to the final-run budget, with pruning (new in revision 4)

**The measured defect.** Revision 1–3 capped each trial at `epoch_fraction = 0.25` → **38 epochs**, patience 5. Two real runs show why that is not merely "a shallower search" (§ 9.3 trim 1's wording) but a **wrong objective**:

| real run (untuned defaults) | epochs run | best epoch | best val MSE | test MSE | const-predictor floor |
|---|---|---|---|---|---|
| KIBA **random** M3_mlp | 113 | **98** | 0.2049 | **0.2029** | 0.7025 |
| KIBA **cold-target** M3_mlp | 31 | 16 | 0.5452 | 0.6072 | 0.7640 |
| KIBA cold-target M2_graphdta (`_MEASURE`) | 16 | **1** | 0.6687 | — | ≈ 0.70 |

The random cell's optimum is at **epoch 98**. A 38-epoch trial therefore ranks configurations by `val MSE @ ≤38 epochs`, which is **not** the quantity the final run reports (`val MSE @ ~98 epochs`), and the two need not even be monotonically related — a high-capacity configuration that wins at 150 epochs can lose at 38, and a fast-converging low-capacity one wins the trial and then plateaus. The sharper failure mode is the third row: when the validation curve peaks at epoch 1 and degrades, **TPE will prefer whichever configuration reaches the mean-prediction plateau fastest**, and will rank it best. The § 6 guarantee would then be *equal across settings and simultaneously meaningless* — exactly the objection a reviewer of an evaluation-integrity paper is primed to make, and the one this paper cannot survive, since its headline is "a cheap model beats a tuned deep one".

**The decision.**

| Element | Revision 1–3 | **Revision 4** | `src/config.yaml` key |
|---|---|---|---|
| Trial epoch budget | 38 (`0.25 × 150`) | **150 — identical to the final run** | `tuning.epoch_fraction: 1.0` |
| Trial patience | 5 | **15 — identical to the final run** | `tuning.patience: 15` |
| Minimum epochs before early stopping can fire | none | **30** (§ 6.5) | `training.min_epochs_before_early_stop: 30` |
| Pruner | none | **ASHA / successive halving**, `min_resource = 30`, `reduction_factor = 3`, rungs at 30 / 90 / 150 | `tuning.pruner: {name: asha, min_resource: 30, reduction_factor: 3}` |
| KIBA trial subsample | 0.40 | **1.0 (cancelled, E4)** | `tuning.kiba_train_subsample: 1.0` |
| Trials per cell | `B = 12` | **`B = 12` kept — see the ranking in § 9.0.4** | `tuning.n_trials: 12` |

**Why a pruner rather than a shorter cap.** A pruner and an epoch cap both save time, but they are not interchangeable: a cap truncates **every** trial at the same wrong point, whereas ASHA truncates only trials that are **already losing to their peers at the same epoch count**, and lets the survivors run to the full budget. The configuration that is finally selected has therefore been evaluated at the same budget the final run uses. No trial is pruned before epoch 30 (`min_resource = min_epochs_before_early_stop`), so the epoch-1 pathology cannot drive a pruning decision either.

**The equal-budget guarantee, re-stated** (this replaces the one-line version above, because pruning changes what "equal" can mean):

1. **Equal trial count** — `B = 12` per cell, every setting, no exceptions.
2. **Equal degrees of freedom** — exactly four tunable hyperparameters per setting, one per logical category (the table above).
3. **Equal per-trial allowance** — identical `max_epochs`, `patience`, `min_epochs` and pruning rule for every setting.
4. **Consumed epochs are allowed to differ between settings, and that is not a handicap.** A model that converges in 40 epochs is not disadvantaged by not needing 150; what would be a handicap is a *lower allowance*. This sentence must appear in the Methods, together with the per-cell log of **trials completed, trials pruned, and total epochs consumed**, so a reviewer can verify that no setting received a larger allowance. The supplement reports that table.
5. RF (C1) is unaffected by epochs; its equality is carried by items 1–2, as before.

### 6.5 Early stopping needs an epoch floor — a defect in my own protocol, found by measurement (new in revision 4)

`training.early_stopping_patience = 15` with no floor terminated the real KIBA cold-target GraphDTA cell at **epoch 16**, because epoch 1 happened to be the lowest validation point. Reading its `train_log.csv` epoch by epoch shows this was **not** convergence and **not** overfitting:

- validation: 0.6687 (epoch 1), then 0.7983, 2.3219, 1.0503, 0.8614, … 0.7772 (epoch 16) — noisy, no trend;
- training: 4.5312 → 0.9431, **falling monotonically and steeply when the run was killed**;
- and training MSE 0.9431 is **still above the constant-predictor floor (≈ 0.70)**, i.e. after 16 epochs the model had not yet learned to beat the mean *on the data it was fitting*.

That is an unconverged optimisation, and the stopping rule manufactured it. Reporting such a run as "cold-start collapse" would be a fabricated finding; our own protocol would have produced it silently.

**Decision:** `min_epochs_before_early_stop = 30`, applied identically to trials and final runs, for every setting. The patience counter may only start once epoch 30 is complete. 30 is chosen as ≈ 2 × the patience window, which is the smallest floor that cannot be dominated by a single fluke epoch; it costs at most `30 × 8.0 s ≈ 4 min` on the heaviest measured cell and it is the cheapest insurance in this document. The floor is recorded in `config.json` and reported in the Methods, because it is a deviation from the stopping rule the original DeepDTA/GraphDTA papers used.

**Measured behaviour of the floor on the first real slice (revision 7).** Every one of the five `davis/coldtarget/M3_mlp` folds stopped at **exactly epoch 30**, with its best validation epoch between **5 and 14** — i.e. for a cheap model under a hard cold split the floor, not the patience counter, is what ends the run, and it forces ~16–25 epochs beyond the selected checkpoint. This is the floor working as specified (the checkpoint kept is still the best one seen), the cost is a few seconds per fold on M3, and the direction is conservative. It is recorded here because it must be stated in the Methods as what actually happened, rather than leaving the reader to infer that these runs converged and stopped on patience.

**Honest note:** 30 is a judgement, not a measured optimum. What *is* measured is that 16 epochs was too few for this cell and that 113 epochs sufficed for another. If a cell still stops at the floor with its training loss descending, the diagnostic flags of § 8.4 catch it rather than the number 30.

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
- When comparing **all settings at once** within a (dataset × regime) cell: **Friedman test over the 5 folds × settings**, followed by **Nemenyi** post-hoc with a critical-difference diagram. Low power with five blocks; reported as a descriptive ranking aid, labelled as such. **Revision 5: the CD diagram is a required deliverable** — see § 7.2.2.
- ~~Pooling the two datasets (10 fold-level observations) is reported as a sensitivity analysis only, since Davis and KIBA are different label scales.~~ **Superseded by § 7.2.1 (revision 5): pooling MSE across the two datasets is now forbidden outright, and only scale-free poolings are permitted.**

#### 7.2.1 Cross-dataset pooling — `results-analyst`'s refusal is upheld, and tightened (revision 5)

`results-analyst` declined to implement a convenience function for the pooled two-dataset comparison, on the grounds that the design itself calls it "a sensitivity analysis only because Davis and KIBA are on different label scales", and that he did not want to make pooling two scales the easy default. **Upheld — and I am going further than he did, because "sensitivity analysis only" was too weak a guard for a quantity that is simply not defined.**

**Forbidden, with no exception:** pooling, averaging, or testing **MSE, RMSE, MAE, `Δ_MSE`, `ν`, `δ`, `T_E` or the noise floors** across Davis and KIBA. Davis labels are pKd (range 5.000–10.796) and KIBA labels are the shifted integrated score (range 0.0–17.200); their squared errors are quantities in different units, so a mean over the ten fold values is not an estimate of anything. A pooled MSE is not a weak result — it is a meaningless number, and no caveat makes it reportable.

**Permitted, as explicitly secondary (no α), and these are the only three:**

1. **Scale-free metrics.** CI, Spearman ρ, Kendall τ-b and `R_CI` (§ 7.4) are rank-based or already normalised, so the 10 fold-level values may be pooled. Reported as a pooled Wilcoxon/bootstrap over 10 observations, labelled "pooled across two benchmarks of different label scales; rank-based metrics only".
2. **The direction of the paired difference.** A **sign test** over the 10 fold-level signs of `MSE(A) − MSE(B)` is scale-free by construction (it uses only which model won in that fold). This is the honest way to ask "does the same model win on both benchmarks" and it is the one I expect to be most useful.
3. **Ratios within a fold.** `MSE(A)/MSE(B)` and `MSE(model)/MSE(Z1_constant)` — the floor-normalised ratio — are dimensionless. The floor-normalised form is preferred because § 11.0 already requires the floor to be printed next to every MSE, so the reader can verify the ratio by eye.

Any pooled number in the manuscript must name which of the three forms it is. `src/stats.py` should expose **only** these three; a generic "pool two datasets" helper must not exist, so that the forbidden operation has no convenient implementation. That is the correct engineering expression of a methodological rule, and it is why the refusal was right.

#### 7.2.2 The critical-difference diagram is required (revision 5)

All the inputs exist (`critical_difference` and the pairwise Nemenyi values are computed). The figure must be **drawn** — by `ml-engineer`/`results-analyst` as part of step 11 of § 12 — and placed in the **supplement**, not among the three main figures locked by `profile.md`. Reasons: the three locked figures are already committed (collapse, convergence, similarity), § 8.2's A5 decomposition is already queued as the natural fourth panel, and § 7.2 itself designates Friedman/Nemenyi a *descriptive ranking aid* — which belongs in a supplement. It must nevertheless be produced and checked in, because a reviewer who sees a Friedman test in the Methods will look for the CD diagram, and "the numbers are in a CSV" is not an answer. If a reviewer asks for it in the main text, it is promoted without re-computation.

### 7.3 Multiplicity — the pre-registered family, pinned setting by setting (**fixed in revision 5**)

> **Why this section was rewritten.** Revision 1–4 said *"each model vs its matched single-view control"* without saying **which** control matches **which** model, and said *"vs C1"* without choosing between `C1a_rf_ecfp` and `C1b_rf_ecfp_aac`. `results-analyst` implemented § 7 correctly but refused to resolve either ambiguity himself, on the grounds that **a "pre-registered" family resolved by the implementer after reading the code is not pre-registered** — and he is right. It is pinned here, before any grid run exists, and it may not be changed afterwards.

#### 7.3.1 The primary family — exactly 36 tests

**Primary metric: MSE only.** The 36 tests below are on MSE, which § 1.2 fixes as the primary metric. The same 36 comparisons on CI, Pearson and Spearman are **secondary** (§ 7.3.3) and do **not** consume α — otherwise the family would be 144 tests and nothing would survive Holm.

**Generating rule (a reader can rebuild the list from this alone):**

```
for dataset in [davis, kiba]:                                  # 2
  for regime in [random, colddrug, coldtarget]:                # 3   -> 6 cells
    for model in [M1_deepdta, M2_graphdta, M3_mlp]:            # 3
        test  model  vs  C1b_rf_ecfp_aac      (family A: "does a shallow learner close the gap?")
        test  model  vs  C2_ligand_only       (family B: "did the model use the protein at all?")
                                                               # 6 tests per cell
6 cells × 6 tests = 36 primary tests
```

Written out for one cell (the other five are identical in structure):

| # | comparison | question it answers |
|---|---|---|
| 1 | `M1_deepdta` vs `C1b_rf_ecfp_aac` | A — RQ2 |
| 2 | `M2_graphdta` vs `C1b_rf_ecfp_aac` | A — RQ2 |
| 3 | `M3_mlp` vs `C1b_rf_ecfp_aac` | A — RQ2, and the **only pure learner-swap** in the family (identical inputs, § 7.3.2) |
| 4 | `M1_deepdta` vs `C2_ligand_only` | B — RQ3 shortcut diagnostic |
| 5 | `M2_graphdta` vs `C2_ligand_only` | B — RQ3 shortcut diagnostic |
| 6 | `M3_mlp` vs `C2_ligand_only` | B — RQ3, and the **true one-factor ablation** (same ECFP4 features, same MLP family, target view deleted) |

The count is unchanged from the approved 36, so the α structure the researcher signed off on 2026-12-05 is untouched: **Holm–Bonferroni within each cell** (6 tests per family) primary, **Benjamini–Hochberg over all 36** reported alongside as the more liberal view. Both shown; neither chosen after the fact.

#### 7.3.2 The two resolutions, with their reasons

**(1) `C1` = `C1b_rf_ecfp_aac`, not `C1a_rf_ecfp`.**

- `C1a` sees **ECFP4 only — no target information at all**, so it is *informationally identical* to `C2_ligand_only` and differs from it only in the learner. Spending α on `model vs C1a` would buy a second test of the same hypothesis already covered by family B, and would make the Holm correction punish us for asking one question twice.
- `C1b` has **exactly M3's inputs** (ECFP4 ‖ AAC) with a different learner, so comparison 3 isolates *the learner* as the single factor. That is the only form in which "does a shallow model close the gap?" is a clean question.
- This is the rationale on which the researcher approved adding `C1b` (§ 13 item 4), and it is already the binding used by the A5 control (`configs/a5.json → settings_map.C1 = C1b_rf_ecfp_aac`). Pinning `C1b` here makes § 7 consistent with § 8.2 instead of silently divergent.
- **`C1a` is not dropped**: it is run across the whole grid (it is the literal wording of the locked scope) and reported as a **secondary** comparison, because it is the configuration closest to #39's claim that RF-ECFP4 beat its own deep model under cold-drug LOO. When quoting #39 we must therefore quote the `C1a` row, while the α-consuming statement rests on `C1b`. Both numbers appear in the main table.

**(2) The "matched single-view control" is `C2_ligand_only`, for all three models, in all six cells.**

- The shortcut documented for these benchmarks is the **ligand/drug-identity** one: #53 (Kanakala 2023) explains good *compound-only* performance as a dataset artefact, #55 (Mattsson & Walters 2026) measure a ligand-only model at r = 0.66, and Atas Guvenilir & Doğan's headline control is `only-ecfp4`. § 0 already rests on exactly this literature. The primary family should test the hypothesis the field has actually raised.
- For `M3` it is a **true single-factor ablation** (identical drug features and learner family, target branch removed), which anchors the family in at least one strictly interpretable comparison; for `M1`/`M2` it is an **information-content** comparison (different drug encoders), and the Methods must say so in those words rather than calling all three "ablations".
- **It is fixed across regimes on purpose.** A rule like "C2 under cold-drug, C3 under cold-target" is defensible in principle, but a family whose membership depends on the regime is one step from a family whose membership depends on the result, and it would be impossible for a reader to verify that we had not chosen per cell after seeing the numbers. One control, all cells, stated in advance.
- **`C3_target_only` is pre-registered as secondary, not dropped.** It carries the complementary diagnostic and it is scientifically load-bearing in two places the design already commits to: § 8.1 row A3 (on Davis's complete 442-target matrix, target-only has real predictive mass) and § 13 item 7 (on KIBA, 229 targets vs 2,111 drugs makes target identity very dense, so a strong target-only is itself a publishable result). It is reported for all six cells with bootstrap CIs and effect sizes — just not α-corrected.

#### 7.3.3 Primary vs secondary — the complete list

| tier | what | α |
|---|---|---|
| **Primary** | the 36 tests of § 7.3.1, on **MSE**, via the § 7.1 grouped bootstrap | **consumes α**: Holm within cell (6), BH across all 36 |
| Secondary | the same 36 comparisons on **CI, Pearson, Spearman, Kendall τ-b** | reported with BCa CIs and effect sizes; **no α**; described as "supporting", never as "significant" |
| Secondary | `M1/M2/M3` vs **`C3_target_only`** (6 cells × 3 = 18), **on MSE** (revision 8, J5) | no α |
| Secondary | `M1/M2/M3` vs **`C1a_rf_ecfp`** (18), **on MSE** (revision 8, J5) — the #39-analogous comparison | no α |
| Secondary | `M1/M2/M3` and all controls vs **`Z1_constant`** and **`Z2_nn_copy`** (§ 8.3) | no α. **But note:** the `Z1` comparison is *not* a hypothesis test in this paper — failing to beat `Z1` on validation is a **training failure** under § 8.4.1, handled there, not here |
| Secondary | between-regime degradations `Δ_MSE`, `R_CI` (§ 7.4) | no α; these are **descriptive effect sizes**, and § 7.4's `R_CI` remains the paper's headline number |
| Secondary | the A5 decomposition `ν`, `δ`, `T_E` (§ 8.2.2) | no α, and gated by § 8.4.2 |
| Secondary | Friedman + Nemenyi over all settings within a cell (§ 7.2) | no α; descriptive ranking aid, labelled as such |
| Secondary | RQ5 rank-stability τ (§ 7.5) | no α |

**No test outside this table may be reported with a p-value.** If a reviewer asks for one, it is run, reported as **post-hoc and exploratory**, and labelled so in the response letter — never folded into the 36.

**The secondary control family, confirmed and pinned (revision 8, J5).** The two `C1a`/`C3` rows above constitute **36 comparisons** (2 controls × 3 models × 6 cells). That family is the one enumerated here in revision 5 (F4, 2026-12-08), **before any grid run existed**; it was computed in full on 2026-12-14, after the first analysis had omitted it. **Late execution of a pre-registered family is not a post-hoc family**, because pre-registration constrains when *membership* was fixed, not when the arithmetic was done — and membership here is fixed by a generating rule a reader can rebuild, as for the primary 36. Three facts make the claim checkable rather than asserted, and **all three must appear in the Methods or the supplement**:

1. **All 36 were computed together and reported irrespective of outcome.** No member was added, dropped, or substituted between revision 5 and execution. A reader may verify the count against this table.
2. **The metric is MSE**, pinned here for the same reason § 7.3.1 pins it: with four metrics these 36 would be 144, and a secondary family whose metric is chosen after the fact is a selection even when it consumes no α. The same comparisons on CI, Pearson, Spearman and τ-b remain available as descriptive columns and must never be presented as a test.
3. **The outcome contradicted the expectation the paper leans on** — `C1a_rf_ecfp` does not beat the deep models under cold-drug on either benchmark (`reports/results-analysis.md` § 4). This is disclosed in the same paragraph as the family's late execution, because a pre-registered family that ran late and then *supported* the authors would deserve more suspicion than one that ran late and refuted them.

These 36 carry **BCa intervals and effect sizes, no α correction, and no significance language**, exactly as the table above states. They may not be promoted into the primary family, and the primary family's count stays 36.

### 7.4 Effect size (no p-value stands alone)

| Quantity | Definition |
|---|---|
| Absolute degradation | `Δ_MSE = MSE(regime) − MSE(random)`, same setting, same dataset |
| Relative retention | `R_CI = (CI_regime − 0.5) / (CI_random − 0.5)` — "what fraction of the achieved ranking skill above chance survives"; CI's chance level is 0.5, so this is the natural normalisation and the paper's headline number |
| Control gap | `G = MSE(model) − MSE(best single-view control)` in the same cell; `G ≥ 0` means the model is not beating a shortcut |
| Cliff's δ | on the per-pair squared-error differences between two settings (non-parametric, no distributional assumption) |
| Cohen's d | **`d_pooled` is the published convention (revision 5):** `d = (mean fold MSE of A − mean fold MSE of B) / s_pooled`, where `s_pooled` is the pooled SD of the two sets of 5 fold means. `d_z_paired = mean(diff)/sd(diff)` is computed and kept in the supplement. **Choice and its honest consequence:** #39 does not state which convention its `d = 1.31` / `d = 4.56` use, so a numerical comparison with it is **not** available in either convention; § 7.4's original justification ("for comparability with #39") cannot be honoured and is withdrawn. `d_pooled` is published because it is what a reader who does not know our pairing structure will assume, and because for positively correlated paired folds it is the **more conservative** of the two (`d_z` is inflated by the pairing and would overstate our effects). Any reference to #39's values is therefore **qualitative** — "the same order of magnitude" at most — and must say so |

### 7.4.1 Implementation facts that must be disclosed in the Methods (revision 5)

`results-analyst` reported three deviations/approximations in `src/stats.py`. None needs a design decision; **all three must appear in the paper**, because each is a place where a reader could otherwise assume something stronger than what was computed.

| fact | what the Methods must say |
|---|---|
| **BCa under the random regime uses a *blocked* jackknife** (2,000 blocks) rather than leave-one-pair-out | Leave-one-out over ~25,000 test pairs would cost 25,000 extra evaluations **per comparison**. The approximation affects the **acceleration constant `a` only**; the resampling mechanism itself is exact and the bias-correction `z₀` is exact. The method is recorded per interval in `accel_method`, and that field name should be cited in the supplement so the claim is checkable |
| **Kendall τ intervals are percentile, not BCa** | τ (§ 7.5) is a function of several independent resampling designs, so no single jackknife defines its acceleration. Percentile is the correct fallback and must be labelled as such in the table, not silently mixed with the BCa columns elsewhere |
| **The Wilcoxon n = 5 floor was verified numerically, not quoted** | § 4.3 and § 7.2 state the two-sided minimum `p = 0.0625` at n = 5; `src/stats.py` reproduces it exactly for a perfect separation across the five folds. The caption should say "verified numerically for our fold count" rather than citing a table |

### 7.5 RQ5 — rank stability

**Which settings are ranked — pinned in revision 5**, for the same reason as § 7.3: τ depends on the set being ranked, so the set may not be chosen after seeing the ranks. **τ is computed over the 7 trainable settings** `M1_deepdta, M2_graphdta, M3_mlp, C1a_rf_ecfp, C1b_rf_ecfp_aac, C2_ligand_only, C3_target_only`. **`Z1_constant` and `Z2_nn_copy` are excluded** and drawn as reference lines instead: `Z1`'s MSE is the constant-predictor floor itself, so its position is fixed by construction and including it would inflate τ (it cannot reverse against anything), and `Z2` does not train, so it has no architecture to rank in #57's sense.

Within each dataset, rank those 7 settings by mean MSE under each regime, then compute **Kendall τ** between regime pairs (random↔cold-drug, random↔cold-target, cold-drug↔cold-target) and count pairwise reversals. This is the direct Davis/KIBA analogue of #57's τ analysis, with bootstrap CIs on τ obtained from § 7.1's resamples. τ over 6 items is coarse; the reversal *count* is reported alongside, as #57 does.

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
| A5 | **C1 / C2 three-arm matched control (COLD / WARM / FULL on a shared evaluation set)** | *nothing is removed* — the training condition is changed at matched size, matched entity count and matched coverage, see § 8.2 | **RQ4: isolates entity novelty (`ν`) from training-set size and diversity (`δ`), with `ν + δ = T_E` exact by construction.** Without this row the whole paper is confounded. Exactly matched on KIBA; on Davis the pair count and the distinct-entity count are provably collinear, so A5 separates novelty from size+diversity *jointly* (§ 8.2.4) |
| A6 | Davis, non-censored test subset (`pKd > 5`) | the censored non-binder mass | 20,931/30,056 Davis pairs sit at pKd = 5; a model can win on MSE by predicting the mode. This row shows whether the ranking of models is an artefact of the censored mass |
| A7 | per-held-out-entity error distribution, cold regimes | — (re-analysis of A1's saved predictions, free) | is the collapse uniform, or driven by a handful of outlier drugs/targets? (#56: "severe target-dependent variability") |

Rows A6 and A7 require **no new training** — both are re-analyses of the saved per-pair predictions (§ 9.3). That is why predictions are persisted.

### 8.2 The confound control, in detail — **rewritten in revision 2** (this is the most important part of the design)

> **What was wrong.** Revision 1 of this section required two incompatible things: that the control's data pool be *the parent cold fold's training pairs*, and that the control's training-pair count be *"matched exactly on Davis"*. Carving a 20 % test block and a validation block out of that pool necessarily leaves ≈ 68.57 % of the parent's training pairs. `dataset-curator` built the manifests to the stated recipe and recorded the contradiction honestly (`SIZE_MATCH_EXACT = false`, ratio 0.6857): **Davis cold-drug 13,942 vs 20,332; KIBA cold-drug 55,603 vs 81,087.** Because the novelty/diversity decomposition is only meaningful if training size and diversity are genuinely matched, the whole of A5 was unsound as specified. § 8.2.1–8.2.6 replace it. The files `davis_ctrl-C1_k3.json`, `davis_ctrl-C2_k3.json`, `kiba_ctrl-C1_k3.json`, `kiba_ctrl-C2_k3.json` are **superseded and must not be loaded by any run** (§ 8.5.4).

#### 8.2.0 The wrong inference we must prevent

**The wrong inference we must prevent.** Suppose M2 scores MSE 0.25 on random and 0.55 on cold-drug. A reader may conclude "the model cannot generalise to unseen drugs". But a cold-drug training set differs from a random training set in **three** ways at once: (i) test drugs are unseen, (ii) the number of training pairs may differ, (iii) the number of *distinct* training drugs is smaller (chemical diversity drops). Only (i) is the phenomenon of interest.

**How much of the confound is already structurally absent — corrected in revision 2.** Two corrections to what revision 1 said here:

- On **Davis the matrix is complete** (every drug has degree exactly **442**, every target-ID degree exactly 68 — measured), so pair count and distinct-drug count are **not two independent axes but one**: `#train pairs = 442 × #train drugs`. It is therefore wrong to say "cause (ii) does not apply to Davis". The honest statement is that on Davis causes (ii) and (iii) are **perfectly collinear and cannot be separated from each other at all**; A5 on Davis separates (i) from (ii)+(iii) jointly, and nothing finer is identifiable. This also has a hard consequence proved in § 8.2.4.
- In **both** datasets the LPT pair-fraction balancing of § 4.2 already removed most of cause (ii) from the main grid: measured training-pair counts are Davis cold-drug **20,332 / 20,774** vs random ≈ 20,581, and KIBA cold-drug **81,077–81,088** vs random ≈ 82,778 — within ~2 %. The confound that actually survives in the main grid is **(iii) distinct-entity count**, which falls to ≈ 68 % of the dataset's entities in every cold fold (Davis 46–47 of 68 drug groups, 265–266 of 379 target groups; KIBA 1,417–1,418 of 2,068 drug groups, 157–158 of 229 targets — all measured from the manifests). **A5 is therefore primarily a diversity control, and that is how the paper must describe it.**

#### 8.2.1 The repaired construction: three arms on one shared evaluation set

The defect of the old recipe was that it built a *new* control split and then compared its metric against a metric measured on a *different* test set. The repair is to fix the **evaluation set first** and define the arms as three *training* conditions scored on exactly those pairs. For each parent cold fold `k` (`k = 0,1,2`; grouping unit `u` = `drug_group` for C1, `target_group` for C2):

```
E(k)  = test_pairs(cold fold k)  ∩  test_pairs(random fold k)        ← the shared evaluation set
V(k)  = val_pairs(cold fold k)                                       ← the shared validation set
S(k)  = pairs( U_te(k) ) \ E(k)        U_te(k) = the cold fold's held-out entities
F(k)  ⊂ U_tr(k)                        fillers, |U_te(k) ∪ F(k)| = |U_tr(k)|
```

| Arm | Training pairs | Are the evaluated entities seen in training? | Cost |
|---|---|---|---|
| **COLD** | the parent cold fold's training pairs, subsampled (seeded, stratified per entity and per y-bin) to `N*(k)` | **No** | **free** when `N*(k)` equals the parent count (always on KIBA); otherwise 1 short run (Davis only, § 8.2.4) |
| **WARM** | `S(k) ∪ pairs(F(k))`, subsampled to `N*(k)` | **Yes** — each evaluated entity contributes its *other* pairs (never `E(k)` itself) | 1 new run per cell |
| **FULL** | the parent **random** fold `k`'s training pairs | Yes, and with the dataset's full entity diversity | **free** |

```
N*(k) = min( |train_pairs(cold fold k)| , |S(k)| + max_pairs_from(|U_tr(k)| − |U_te(k)| fillers) )
```

Three properties make this sound, and each is an assertion in the manifest audit:

1. **`E(k)` was never trained on by any of the three arms.** For COLD and WARM it belongs to held-out entities (and `E ∩ S = ∅` by construction); for FULL it is part of the random fold's own test block. This is exactly why intersecting with the random fold's test set is the trick that makes the FULL arm free.
2. **COLD and WARM are matched exactly** on: number of training pairs (`N*`), number of distinct training entities of the grouping side (`= |U_tr(k)|`), number of distinct entities of the *other* side (target coverage for C1, drug coverage for C2), validation set (`V(k)`, identical), evaluation set (`E(k)`, identical), and hyperparameters (both use the parent cold regime's HPO-selected configuration — **no new HPO**, so the equal-budget guarantee of § 6 is untouched). They differ in **exactly one** thing: whether the evaluated entities appear in training.
3. **The arms are paired per pair**, so § 7.1's grouped bootstrap applies directly to the per-pair differences, resampling by entity.

#### 8.2.2 The decomposition — now exactly additive, with a changed meaning

```
T_E(k) = MSE_COLD(E(k)) − MSE_FULL(E(k))          shared-evaluation-set total gap
ν(k)   = MSE_COLD(E(k)) − MSE_WARM(E(k))          NOVELTY     (matched size, matched diversity)
δ(k)   = MSE_WARM(E(k)) − MSE_FULL(E(k))          SIZE + DIVERSITY
ν(k) + δ(k) = T_E(k)                               exact, by construction, for every k and every setting
```

The identity is now **arithmetically exact** — all three numbers are means of squared errors over the *same* pairs, so the two differences telescope. It holds irrespective of any residual imperfection in the matching; what an imperfect match biases is **where the boundary between `ν` and `δ` falls**, not the identity. That distinction has to be stated in the paper in these words.

**What `T_E` is not.** `T_E(k)` is *not* the main table's headline gap `MSE(cold regime, full test fold) − MSE(random regime, full test fold)`. The two differ because they are computed on different pair sets (`E(k)` is the ≈ 20 % of the cold fold's test block that also fell in the random fold's test block). Both are reported:

- the **main table** keeps the between-regime gap, because that is the quantity the literature's numbers are comparable to;
- the **A5 block** reports `T_E`, `ν`, `δ` and the **novelty share** `ν/T_E` (reported only when `T_E` is bounded away from 0; otherwise report `ν` and `δ` in absolute units and no ratio);
- a **reconciliation row** reports `MSE_COLD(E(k))` beside `MSE_COLD(full cold test fold)` so the reader can see how representative `E(k)` is of the whole cold test block. The claim "`ν` explains X % of the collapse" may be made **only** with respect to `T_E`, with the reconciliation row visible. Any attempt to apply the share to the main table's gap is an extrapolation and is forbidden by § 8.4.

#### 8.2.3 What is matched, what is allowed to differ (the table a reviewer will look for)

| Property | COLD vs WARM | How enforced |
|---|---|---|
| Evaluated pairs | **identical** | both scored on `E(k)` |
| Validation pairs (early stopping, model selection) | **identical** | both use `V(k)` |
| Hyperparameters, tuning budget, epochs, seed policy | **identical** | parent cold-regime HPO config; seed = `f(fold, setting, arm)` |
| Number of training pairs | **identical** `N*(k)` | seeded subsampling of whichever side is larger; asserted |
| Number of distinct training entities (grouping side) | **identical** `= |U_tr(k)|` | filler count fixed at `|U_tr(k)| − |U_te(k)|`; asserted |
| Distinct entities on the non-grouping side (coverage) | **identical** | filler selection is coverage-first; asserted |
| *Which* molecules/sequences are in training | **differs — unavoidable** | WARM swaps `|U_te(k)|` of the parent's training entities for the evaluated ones. Matching is in **amount**, not identity. Must be stated in Methods |
| Per-entity training density of the evaluated entities | WARM ≈ 80 % of their pairs, FULL ≈ 69 % | measured per fold and reported; `warm_seen_fraction` is configurable (§ 8.5.2) if a reviewer asks for the stricter match — **verified implemented** (revision 4: the auditor confirmed `0.5` really shrinks the eligible pool) |
| Selection criterion vs evaluation regime | WARM is early-stopped on a *cold* validation set while evaluated warm | declared limitation; biases WARM downward → **under-estimates `ν`** (conservative for the paper's headline). **Revision 6:** this deliberate mismatch is exactly why the WARM arm is **exempt from § 8.4.1 criterion 1** and judged instead by § 8.4.2 condition 1 on `E(k)` — applying a cold-validation floor test to a warm-evaluated arm quarantined a model that beats its floor by 46 % where it is scored (A3-C3). The magnitude of the bias is now **measured**, not asserted: the `selection_sensitivity` block reports WARM at its cold-selected best and at its last epoch |

**The FULL arm is reused, not matched.** It carries the random regime's own validation set and the random regime's HPO configuration, because it *is* the main-grid random run. Both differences favour the FULL arm, so they inflate `δ` and deflate `ν_share` — the same conservative direction as the two rows above. All three biases must be listed in the Results text with their directions; none of them touches the exactness of `ν + δ = T_E`.

#### 8.2.4 Per-dataset feasibility — measured, and it is not the same on the two benchmarks

Computed on the real manifests (`experiment/data/splits/*_k5.json`, local run 2026-12-07; the script belongs in `src/a5_control.py --dry-run`):

**A complete matrix makes exact matching impossible.** On Davis every drug has exactly 442 pairs, so the `|U_tr|` training entities of a cold-drug fold own exactly `442·|U_tr|` cells in total. The WARM arm must contain the evaluated entities **and** must exclude `E(k)`, hence `N_WARM ≤ 442·|U_tr| − |E(k)| = N_parent − |E(k)|`. **The deficit equals the evaluation-set size exactly** — no construction can avoid it while holding the distinct-entity count fixed.

*(Revision 3: the Davis C2 and KIBA capacity columns are corrected — see changelog D1. Every value below was re-derived with a single `group_by` degree map and agrees with `ml-engineer`'s independent implementation.)*

| cell | folds | `N_parent` | `|E(k)|` | WARM capacity | `N*` = matched size | deficit vs parent | COLD arm |
|---|---|---|---|---|---|---|---|
| **Davis, C1 (cold-drug)** | 0 / 1 / 2 | 20,332 | 1,265 / 1,224 / 1,319 | 19,067 / 19,108 / 19,013 | = capacity | **6.22 / 6.02 / 6.49 %** | **must be retrained** at `N*` (3 fold-cells) |
| **Davis, C2 (cold-target)** | 0 / 1 / 2 | 20,536 / 20,536 / 20,604 | 1,187 / 1,134 / 1,255 | **20,369 / 20,286 / 20,165** | = capacity | **0.81 / 1.22 / 2.13 %** | **must be retrained** on all three folds (every deficit exceeds the 0.5 % reuse tolerance) |
| **KIBA, C1 (cold-drug)** | 0 / 1 / 2 | 81,087 / 81,077 / 81,077 | 4,730 / 4,754 / 4,751 | 94,924 / 94,880 / 94,883 | = `N_parent` | **0.00 %** (headroom 17.0 %) | **free** |
| **KIBA, C2 (cold-target)** | 0 / 1 / 2 | 81,089 / 81,097 / 81,088 | 4,712 / 4,753 / 4,690 | 96,689 / 97,164 / 96,695 | = `N_parent` | **0.00 %** (headroom 19.2–19.8 %) | **free** |

Why the datasets differ, and why Davis cold-*target* behaves unlike Davis cold-*drug*: exact matching needs **degree heterogeneity** among the candidate fillers, so that `|U_tr| − |U_te|` of them can carry as many pairs as `|U_tr|` of them minus `|E|`. Davis drug degrees are **constant (442)** → **zero** slack → deficit `= |E|` exactly (1,265 / 1,224 / 1,319). Davis *target-group* degrees range **68 to 1,020** (the 15-ID `ABL1` group is one node with 1,020 pairs) → **partial** slack: dropping the `|U_te|` smallest-degree groups instead of the actual held-out ones recovers most but not all of the deficit, which falls from ~6 % to **0.81–2.13 %** but **never reaches 0 on any fold**. KIBA drug degrees range **11–184** (median 32) and target degrees **11–1,452** (median 567) → large slack, exact match on every fold with **17–20 % headroom**.

A closed-form sanity bound that any implementation must satisfy, and which my revision-2 figures violated: with a complete-matrix side of constant per-ID degree `g`, the `|U_te|` dropped groups carry at least `g·|U_te|` pairs, so
`capacity ≤ N_parent − g·|U_te| + (|pairs(U_te)| − |E|)`.
For Davis C2 fold 0 that is `20,536 − 68·74 + 4,865 = 20,369` — attained exactly. **`src/a5_control.py --dry-run` asserts this bound**, which is what caught the error.

**Consequences, stated plainly:**

1. **A5 is indispensable on KIBA and it is exactly matched there.** Nothing is approximate on KIBA.
2. **A5 is *not* meaningless on Davis** — the thing it controls (distinct training drugs 46–47 vs 68, i.e. −32 % chemical diversity at nearly constant pair count) is large and real. But it is **weaker** on Davis: it cannot separate (ii) from (iii) at all (collinearity), and it carries a training-pair deficit of **6.0–6.5 % on cold-drug and 0.8–2.1 % on cold-target**.
3. Both Davis deficits are handled by **retraining the COLD arm at the same `N*`**, which restores exactness. Revision 3: this is **all 6 Davis fold-cells**, i.e. **24 runs (18 GPU + 6 CPU)**, not the 16 stated in revision 2 (§ 9.2). **This is the only new cost of the A5 repair.** The upside of the correction is that Davis C2 is now exactly matched too, instead of being reported with a 0.15 %/4.11 % mixture.
4. If that cost is refused, the fallback `match_train_pairs: "exact_by_extra_entities"` (§ 8.5.2) matches the pair count at zero cost by giving WARM **3 extra filler drugs** (46 → 49, +6.5 % diversity). Its bias direction is the opposite and **anti-conservative**: a more diverse WARM arm looks better, which *inflates* `ν`. It is therefore the second choice, and if used it must be named in the Results caption.

#### 8.2.5 Scale

A5 runs **4 settings (M1, M2, M3, C1) × 2 datasets × 2 controls × 3 folds = 48 WARM runs** (36 GPU + 12 CPU), **plus all 6 Davis fold-cells × 4 settings = 24 matched-COLD runs** (18 GPU + 6 CPU) — revision 3, D1. The FULL arm and all KIBA COLD arms are **re-analyses of saved `predictions.parquet` files restricted to `E(k)` — zero runs**. 3 folds rather than 5 is the § 9.3 trim; because the FULL and KIBA-COLD arms are free, `T_E` can additionally be reported on **all 5 folds** at no cost, and is.

#### 8.2.6 If the novelty component is small

**If `ν` is small and `δ` large, the "cold-start collapse" headline is wrong and we must say so** — the paper is then a paper about *data diversity*, not about entity novelty, and § 8.4 forces that rewording. That is precisely why this control is non-negotiable, and why its arithmetic had to be repaired rather than papered over.

### 8.3 Free analytic references (zero GPU, flagged as a scope addition)

Two reference points cost nothing and pre-empt obvious reviewer questions:

- **Constant predictor** (`ŷ = mean(y_train)`): the MSE floor. On Davis, with 69.64 % of labels at pKd = 5, this floor is low and must be printed next to every model's MSE, otherwise the MSE column is uninterpretable. **Measured dataset-level values are in § 11.0** (Davis 0.8005 / 1.0963 non-censored, KIBA 0.7005); the per-fold value is recomputed on each test set. The companion noise ceiling is § 2.5.
- **Nearest-neighbour copy baseline**: `ŷ(d,t) = y(d*, t)` where `d*` is the training drug with the highest ECFP4 Tanimoto to `d` (and the symmetric version for cold-target). #52 (Ong et al. 2023) showed a nearest-neighbour copy **matches** a DeepDTA-class CNN under per-inhibitor folds. If that reproduces here it is the single most quotable result in the paper.

Both are deterministic, CPU-only, seconds to compute. **Both are additions to the locked scope and need approval** (§ 13, item 3).

### 8.4 Interpretation protocol, written down in advance

| Observed pattern | Permitted conclusion | Required qualifier |
|---|---|---|
| Deep collapses, RF holds, **`ν` large relative to `T_E`**, equal budget verified, ligand-only well below the full model | Deep inductive bias does not transfer to unseen entities on these benchmarks; a fingerprint-based shallow model is the more robust choice at this data scale | Two kinase-centric benchmarks only; 68 drugs on Davis; no claim about larger/chemically broader data. The share is relative to `T_E`, **never** to the main table's gap (§ 8.2.2) |
| Deep collapses, RF holds, but **`δ` dominates** | The effect is training-set size/diversity, **not** novelty. Headline must be reworded | report both components explicitly, with the § 8.2.3 "what differs" table |
| **`ν` and `δ` disagree in sign between Davis and KIBA** | Report as a dataset-dependent finding, not a general one | expected a priori: on Davis (ii) and (iii) are collinear and the WARM arm carries a −6 % pair deficit (§ 8.2.4); on KIBA the match is exact. The KIBA decomposition is the load-bearing one |
| `ν` is small **and** `T_E` is small (the shared evaluation set happens to be easy) | **No decomposition claim at all.** Report `ν`, `δ` and the reconciliation row and stop | the novelty share `ν/T_E` is not defined when `T_E` is within its own bootstrap CI of 0 |
| Deep collapses and **ligand-only ≈ full model under random** | The random-split advantage was a drug-identity shortcut, not interaction modelling | cite #53, #55, Atas Guvenilir & Doğan |
| Everything collapses, including RF and both controls | The cold task may be near-unlearnable at this scale | must report the constant-predictor floor and the NN-copy reference, or the result is uninterpretable |
| Deep does **not** collapse | Report it. A negative result against our own expectation is the most valuable outcome here | check for a split bug before believing it (§ 4.1 assertions) |
| **A setting does not beat the constant predictor on its own VALIDATION set** (measured: M2 cold-target, best val 0.6687 at epoch 1 vs floor ≈ 0.70) | **None. This is a training failure, not a result.** It is reported in the Methods/supplement as a failed cell with its diagnostics, **never** as a model row in the main table and **never** as evidence about cold-start difficulty | mandatory, revision 4 / § 8.4.1. `beats_constant_on_val = false` or `best_epoch_is_first = true` ⇒ the cell is quarantined until re-run under § 6.5 |
| A setting beats the constant predictor on validation but only narrowly on test (measured: M3 cold-target, test 0.6072 vs floor 0.7640 — a 20.5 % improvement) | "Under cold-target this setting retains little predictive signal beyond the training mean" | the floor **must** be in the same table cell (§ 11.0); "little" must be quantified as the % improvement over the floor, never left qualitative |
| **Every** setting — including RF, ligand-only, target-only and the Z2 nearest-neighbour copier — fails to beat the constant predictor **on validation** across **all `B` trials** of the cell | the task-level statement of § 8.4.1 may be made, in the restricted wording given there | this is the only route to a "near-unlearnable" claim, and it requires the § 8.4.1 checklist to be fully satisfied |

#### 8.4.1 Training failure vs an unlearnable task — the boundary, written before the runs

The measured cells make this non-hypothetical: one model sat **at** the floor (M2 cold-target) and another **just above** it (M3 cold-target, 20.5 % better than the mean). These two situations must not be reported in the same language, and neither may be reported as "deep learning fails at cold-start" without passing the test below.

**Definitions, computed per run by the pipeline (`val_reference_levels`, audit RM-8). Revision 6 adds the margin, the scope rule and the granularity rule.**

```
const_val(run)        = MSE on fold.val of the constant predictor ŷ = mean(y_train)
margin                = config.yaml training.quarantine_margin_frac = 0.01
floor_ratio           = best_val_mse / const_val                  ← ALWAYS printed, per run

criterion 1 (validation floor):
    fails  ⇔  best_val_mse  ≥  const_val · (1 − margin)
           i.e. a model must beat its own floor by at least 1 % to count as a model

criterion 2 (degenerate selection):
    fails  ⇔  best_epoch == 1  AND  the training loss was still decreasing at the stopping epoch
```

**The 1 % margin, and why it is in this direction (revision 6, G4).** The bare strict inequality was verified to turn on the fourth decimal: `0.79999` against a floor of `0.8` survived and `0.80001` was quarantined. On a cold split whose entire premise is that models sit *near* the floor, which side a single validation fold lands on is partly sampling noise, so a cell could be destroyed or spared by noise. The margin therefore makes it **harder** to be counted as a model, not easier — the band `[0.99 · const_val, const_val]` is now quarantined as well. That is the safe direction: the risk this gate exists to prevent is publishing a mean-predictor as a model, not the reverse. **1 % is a judgement, like § 6.5's 30-epoch floor**, chosen to be ~20× smaller than the smallest improvement this paper would call meaningful (the measured M3 cold-target cell beats its floor by **20.5 %**) and far larger than the fourth-decimal flips above. Because `floor_ratio` is published for every run, a reader may apply any other threshold without re-running anything.

**Scope — which runs criterion 1 applies to (revision 6, G1).** Criterion 1 is valid only where the validation set is drawn from **the same distribution the run is judged on**:

| run class | criterion 1 | criterion 2 | why |
|---|---|---|---|
| main-grid runs (all regimes), HPO trials, R6 calibration | **applies** | applies | the validation fold and the test fold come from the same regime |
| A5 **COLD** arm | **applies** | applies | cold `V(k)`, cold evaluation — matched |
| A5 **FULL** arm | **applies** | applies | it *is* the main-grid random run, and `E(k)`'s entities are inside its training set |
| A5 **WARM** arm | **EXEMPT** | applies | **reason: distributional mismatch.** § 8.2.3 gives it a **cold** `V(k)` *on purpose* while it is evaluated **warm** on `E(k)`; the floor test on that set is invalid by construction (measured: quarantined at 1.1356 vs 0.8426 while beating its floor by 46 % on `E(k)`). Its floor test is **§ 8.4.2 condition 1, on `E(k)`** |
| **§ 8.3 analytic references** (`Z1_constant`, `Z2_nn_copy`) | **EXEMPT** | **EXEMPT** | **reason: they are not trained** — a different reason from WARM's, and the two must not be conflated. `Z1` **is** the constant predictor, so `val_mse == const_val` by definition and *any* margin puts it on the failing side; neither reference has epochs, so criterion 2 is **undefined** rather than passed. Measured on the first real slice: all five folds of `Z1` were flagged `TRAINING FAILURE` and, with the cell-level rule below, the `Z1` row **vanished from `main_table.csv`** — deleting the very reference line that § 8.3 and § 11.0 require to be printed beside every MSE |

**The two exemptions are not the same exemption.** WARM is exempt from **criterion 1 only**, because the *set* the criterion was measured on is the wrong set for that arm; it remains fully subject to criterion 2, since a degenerate epoch-1 checkpoint is a training failure under any distribution. The analytic references are exempt from **both**, because the criteria presuppose a training process that does not exist for them: criterion 1 asks "did training beat the mean?" of a model that *is* the mean, and criterion 2 inspects an epoch trajectory they do not have. Any future setting added to the design must be placed in this table explicitly, with its reason stated, rather than inheriting a neighbour's exemption.

**What is published for an exempt analytic reference.** Nothing is hidden by the exemption: `analytic_reference_exempt_from_8_4_1 = True` is recorded in the run, `floor_ratio_val` is published as a **diagnostic** (for `Z1` it is 1.000 by construction, which is itself a free correctness check — measured: `Z1` returned `mse 0.801365`, exactly matching the Davis cold-target constant-predictor floor column), and the § 8.4.1 / RM-8 warning continues to be printed for every run that triggers it.

The exemption is **narrow by design**: criterion 2 still applies to WARM, because a degenerate epoch-1 checkpoint is a training failure regardless of which distribution anything is measured on. And the exemption is safe in the direction that matters: if cold-validation selection picks a worse-than-available WARM checkpoint, WARM scores worse on `E(k)`, which *under*-estimates `ν` — the conservative direction already declared in § 8.2.3. Its magnitude is no longer merely asserted: the `selection_sensitivity` block (RM-9) reports WARM scored at its cold-selected best **and** at its last epoch, so the bias is bounded by measurement.

**Granularity — the publishable unit is the cell; the mean is never taken over survivors (revision 6, G5).** Flags are computed per run (i.e. per fold). Then:

| situation | what the main table publishes |
|---|---|
| no fold flagged | the normal 5-fold mean ± SD |
| **1 … ⌊n/2⌋ folds flagged** | the **all-folds** mean ± SD (flagged folds **included**), plus `n_folds_flagged`, plus the per-fold values, plus a table footnote naming the flagged folds |
| **a majority of folds flagged** | **no mean at all** — the cell is quarantined entirely and appears as "training failure (k/5 folds)" |

**Averaging the surviving folds is forbidden.** It filters on a criterion correlated with the outcome, and the audit measured the damage: a 5-fold cell with folds 0 and 2 flagged published `mse_mean = 0.5000` where the honest five-fold mean was **0.6600** — a **24 % optimistic bias**. For the A5 decomposition the suppression stays at **fold** level (each fold's `ν`/`δ` is its own quantity), with the cell-level parent check carried by § 8.4.2 condition 2.

**Required response to a flagged cell**, in order: (1) it is re-run under § 6.5's epoch floor; (2) if it still fails, the full `B`-trial HPO study for that cell is inspected and the number of trials that also failed is reported; (3) *(harmonised with G5 in revision 8, J4)* **a majority-quarantined cell is excluded from every A5 decomposition**, as either the parent cold cell or the A5 COLD arm's own cell (§ 8.4.2 condition 2, clauses (a) and (b)); a **minority-flagged** cell is **not** excluded — it publishes a mean, so there is a published collapse to decompose — but its flag sentence travels with every `ν`, `δ` and `ν_share` derived from it. A single failed configuration is a failed configuration — nothing more.

> **Why item 3 was amended (revision 8).** It was written in revision 4, when "flagged" and "deleted from the main table" were the same thing; G5 (revision 6) separated them and did not rewrite it, so read literally against G5 it contradicted § 8.4.2 condition 2 for a minority-flagged parent — which is exactly the disagreement the fifth audit and `results-analyst` independently reported. The vocabulary is now single: **flagged** is a per-fold fact, **minority-flagged** is a cell that publishes with a flag count, **majority-quarantined** is a cell that publishes no mean. Only the last one blocks anything.

**The task-level claim** ("the cold task may be near-unlearnable at this scale", § 8.4's last row) may be made **only** when all five hold, and the paper must list them:

1. **every** setting in the cell fails to beat `const_val` — including the shallow RF, both single-view controls, and the Z2 nearest-neighbour copier (a non-parametric reference that does not train at all, so it cannot fail for optimisation reasons);
2. the failure survives the § 6.5 epoch floor and is not an artefact of early stopping;
3. **a majority of the `B = 12` HPO trials** for each setting also fail — i.e. it is the cell, not the configuration;
4. the **same** cell succeeds under the *random* regime (the random-split cell of the identical dataset × setting beats its floor), which localises the failure to the split regime rather than to our implementation;
5. the § 2.5 noise ceiling and the § 11.0 floors are printed alongside.

**Permitted wording, and it is deliberately narrow:** *"within our search space and training budget, no configuration of any of the nine settings beat a training-mean predictor on held-out validation data for `<dataset × regime>`."* **Forbidden:** "the task is unlearnable", "deep learning cannot do cold-start", or any sentence whose subject is the task rather than our models and our budget. The distinction is the difference between a reportable negative result and an overclaim, in both directions: an unconverged run is not evidence about the task, and a genuinely floor-bound cell is not evidence that our code is broken.

#### 8.4.2 `ν_share` is suppressed unless every arm is a model (mandatory, revision 4)

The verification runs produced `ν_share = 0.8696` with the **COLD arm at MSE 1.1684 against a constant-predictor floor of 1.1032 on the same `E(k)`**. The numerator of that share was therefore *(a model that fails to beat the mean)* − *(a model that beats it)*: it measured a training failure, not entity novelty, and publishing it would have been an invented finding with a real number attached.

**Gate — six conditions as of revision 8.** `ν_share` is computed and reported **only if all** of the following hold for the `(dataset, control, fold, setting)` row; otherwise `nu_share` is written as `null` with `nu_share_suppressed_reason`, and `ν` and `δ` are reported in absolute units only:

1. `mse_cold_E`, `mse_warm_E` **and** `mse_full_E` each beat the constant-predictor MSE on `E(k)` (`ŷ = mean(y_train)` of the respective arm) **by at least the § 8.4.1 margin of 1 %** — i.e. `mse_arm_E < const_floor_E · 0.99`, with `floor_ratio_E` printed per arm. *(Revision 6: the margin is inherited from § 8.4.1 so that the two gates cannot disagree about what "beats the floor" means — the class of defect A3-C3 belonged to.)* **This is the arm-level "is it a model?" test, and for the WARM arm it is the only one** (§ 8.4.1 scope table).
2. *(rewritten in revision 6, G2; re-worded in revision 8, J2, to use G5's vocabulary)* **All three of the following hold:**

   **(a) the parent main-grid cold cell** for this `(dataset, setting)` — i.e. the cell of the regime the control is built from, `colddrug` for C1 and `coldtarget` for C2 — **publishes a mean under § 8.4.1's granularity rule, i.e. it is not *majority*-quarantined**. A **minority-flagged** parent (1 … ⌊n/2⌋ folds flagged) satisfies this clause, and the row then carries the parent's flag sentence ("k of n folds did not beat the training mean on validation", with the folds named) in **every** table cell, caption and sentence that shows its `ν_share`;

   **(b) the A5 COLD arm's own cell** for this row — its `n_folds` A5 folds, judged by the same § 8.4.1 granularity rule — **is likewise not majority-quarantined**; and

   **(c) no A5 arm of this row is flagged by § 8.4.1 criterion 2** (`best_epoch == 1` ∧ training loss still falling).

   **"Quarantined" in this condition means § 8.4.1's majority row, and nothing else.** "The parent has **any** flagged fold" is explicitly **not** the trigger, and an implementation that uses `.any()` here is non-compliant (`src/a5_control.py` as of 2026-12-14 is; see the revision-8 changelog, J2). Three reasons, in order of weight:
   - **Condition 2 is a cell-level existence check, not a fold-level validity check.** What it protects against is decomposing a collapse that the paper does not publish: if the parent publishes no mean at all, the A5 block would become the only cold number in print for that `(dataset, setting)` and would smuggle a withheld result back in through the side door. That failure mode binds exactly at the "publishes no mean" boundary — the majority row — and nowhere else.
   - **The fold-level protection the decomposition actually needs is condition 1**, which tests each arm against the constant-predictor floor **on `E(k)`**, the set that arm is scored on. Importing the parent's *validation*-fold flags as a fold-level veto is the error class A3-C3: judging an arm on a set it is not evaluated on.
   - **The parent's flags are not even commensurable with the A5 folds.** The parent has `n = 5` folds and the A5 row has `n_folds = 3`; on Davis the A5 COLD arm is a *different run*, retrained at `N*`, and on KIBA it is the main-grid run restricted to `E(k)`. A per-fold veto across that mapping is not defined, which is why clause (b) judges the COLD arm on **its own** cell instead.

   **Direction of this re-wording (revision 8, J2):** relative to the `.any()` implementation it can only ever **add** `ν_share` rows, never remove one. **It adds none on the current grid:** the single affected row, `davis/C1/M3_mlp`, remains suppressed by condition 1 (fold 2 floor ratio 1.102820) and by clause (b), since `davis/a5-C1 cold M3_mlp` is itself majority-quarantined at 2 of 3 folds. The re-wording is therefore a compliance fix, not a result change — but it must still be implemented and re-run, because the next re-aggregation must not depend on which of two rules the code happens to encode.

   The revision-4 wording ("all three arms pass § 8.4.1") remains **withdrawn**: it applied a cold-validation floor test to the WARM arm, which § 8.2.3 deliberately mismatched, and thereby made this gate unsatisfiable whenever the cold regime was hard — the only case in which A5 is interesting (A3-C3).
3. `T_E` is bounded away from zero by its grouped-bootstrap **BCa** interval (§ 8.2.2, § 7.1). **A percentile interval does not license this condition** (revision 6, G6): if BCa is unavailable or falls back, the gate returns `passes = False` with `reason = "bca_unavailable_percentile_only"`, and the percentile interval is reported descriptively only. `src/stats.py` now exists and implements this.
4. `identity_residual < 1e-9` (§ 8.5.5).
5. *(new in revision 6, G6)* **`n_units ≥ 30`**, where `n_units` is the number of independent resampling clusters (held-out grouping entities) available to the `T_E` bootstrap in that fold. Below 30 the BCa corrections are outside the regime where they are a refinement rather than a guess, and the gate fails with `reason = "n_units_below_30"`.
6. *(new in revision 8, J3 — `results-analyst`'s remedy for audit M2, upheld and promoted from a reporting convention to a gate condition)* **`δ ≥ 0` at the point estimate.** Where `δ < 0` the WARM arm scored *worse* than the FULL arm on the same `E(k)`, so `ν > T_E`, the ratio exceeds 1 and its complement is negative: it is not a share of anything. The gate fails with `reason = "delta_negative_share_not_defined"`, and `ν`, `δ`, `T_E` **and the raw ratio** are all still printed in absolute units with their BCa intervals — nothing is hidden, only the reading of the ratio as a percentage is withheld.

   **Why a condition rather than a convention.** This gate is the one place where the share's definedness is adjudicated and the only place that emits a machine-checkable `nu_share_suppressed_reason`; a convention stated in prose is lost at the next re-aggregation. The trigger is a **sign**, not a magnitude, so it cannot be tuned after the fact, and it is evaluated on **all 16** pooled rows rather than on the two where it bites.

   **A weaker companion flag that does *not* suppress.** Where `δ`'s BCa interval **contains 0** the share **is** published, with the note that its complement is not measurably positive (on the current grid: `davis/C1/C1b` 0.9390 [0.8593, 1.0078]; `davis/C2/M1` 0.9428 [0.7949, 1.0743]; `kiba/C2/C1b` 0.9710 [0.9423, 1.0044]). The asymmetry between condition 6 and this flag is deliberate: a point ratio above 1 is **undefined as a share** (an arithmetic fact about the quantity), while an interval touching 0 is **uncertainty about the complement** (a statistical fact about the estimate). The first must remove the number; the second must annotate it.

   **Direction (revision 8):** condition 6 **removes** two previously published numbers — `davis/C2/C1b_rf_ecfp_aac` 1.0319 and `kiba/C1/M3_mlp` 1.0244 — and adds none.

**Why 30, and what it costs us (revision 6, G6/G7).** BCa's bias (`z₀`) and acceleration (`a`) corrections are first-order asymptotic in the number of *independent* units; the working floor for a cluster bootstrap is 30–50. The measured diagnostic at `n_units = 14` (Davis cold-drug) is decisive: percentile `[0.3476, 1.0393]` vs BCa `[0.3901, 1.1156]` — the correction shifts **both** ends by ≈ 0.04–0.08 on an estimate of 0.66, i.e. ~10 % of the estimate, and a resample there contains a median of only **9 distinct** clusters. A correction of that size at that sample size is not a refinement.

**At which level the gate's `n_units` is counted — and this is what rescues the design (revision 6, corrected).** The `T_E` inference is performed **pooled over the three A5 folds**, with the resampling unit the grouping entity, exactly as § 7.1 step 1 already prescribes for the main grid ("pool the per-pair predictions across the folds, resample units"). That is legitimate here for a reason that must be checked rather than assumed, so it was **measured**: the units appearing in `E(k)` are **disjoint across the three folds** for all four controls (`sum of per-fold counts == pooled count`, verified), because the parent folds are entity-grouped. No entity is therefore counted twice and no replicate reuses an entity across folds.

| control | units in `E(k)` **per fold** (measured) | **pooled over 3 folds** (measured) | status of its `ν`/`δ` claim |
|---|---|---|---|
| **KIBA C1** (cold-drug) | 408 / 407 / 405 | **1,220** | **inferential** — the paper's load-bearing decomposition |
| **KIBA C2** (cold-target) | 46 / 45 / 45 | **136** | **inferential** |
| **Davis C2** (cold-target) | 74 / 76 / 76 | **226** | **inferential**, read in the light of Davis's other limits (§ 8.2.4 collinearity) |
| **Davis C1** (cold-drug) | **14 / 14 / 14** | **42** | **passes the floor but sits in the marginal 30–50 band** → BCa **and** percentile intervals both printed, `n_units = 42` printed beside them, and the language stays exploratory |

**Per-fold `T_E` intervals are not gate-eligible for any control**, and on Davis C1 in particular a per-fold interval has `n_units = 14` — precisely the sample on which the measured percentile-vs-BCa disagreement of ~10 % of the estimate was demonstrated. Per-fold `ν` and `δ` are still reported as descriptive values with their point estimates (they are needed for § 8.2.2's per-fold identity check), but **no per-fold confidence interval licenses `ν_share`**.

**This correction is recorded rather than quietly applied.** My first ruling in this revision was to declare the whole Davis A5 descriptive on the strength of the auditor's `n_units = 14`. That number is right **per fold** and his judgement on it is right, but the inference level was mine to specify and § 7.1 had already specified it: pooled. Measuring the pooled counts changed three of the four rows. Davis C1 is still the weakest cell and still carries exploratory language, so the substance of his recommendation survives; what changes is that the decomposition is not thrown away on the dataset where § 8.2.4 already showed the control is weakest for an unrelated reason. The Results section must state that the Davis A5 intervals are the weaker ones and that the decomposition claim rests on KIBA (§ 8.4, § 4.3's "68-drug problem").

**Reporting requirement (G6).** For **every** row with `n_units < 30`, the percentile interval is printed beside the BCa one and `n_units` is printed in the same table. The columns already exist; they must be surfaced, not merely stored.

`ν` and `δ` themselves remain meaningful and are still reported when condition 1 fails, **but** with an explicit flag in the caption that at least one arm does not beat the training mean, so the reader cannot mistake a failure gap for a novelty gap.

> **Which failures this sentence covers, and which it does not — the fifth cross-clause disagreement, ruled in revision 8b (L6; audit 6 M3).** Read without a scope, the sentence above collides with § 8.4.1 required-response item 3 as harmonised by J4 ("a majority-quarantined cell is excluded from **every** A5 decomposition"), and the implementation took this sentence's side: `davis/C1/M3_mlp` prints `ν = +0.359474`, `δ = +0.063263`, `T_E = +0.422737` in Table 6 although its A5 COLD-arm cell is majority-quarantined 2 of 3. **Ruling: J4 governs, and the two clauses are scoped so that their domains no longer overlap.**
> - **Conditions 1, 3, 4, 5 and 6** concern the *quality or definedness of a quantity* in a cell that is itself publishable. There the sentence above holds: the identity `ν + δ = T_E` is exact by construction, the components are informative, and printing them with a flag is more honest than a blank. **Unchanged.**
> - **Condition 2** concerns whether *the cell exists as a published result at all*. Where it fails by majority-quarantine — clause (a) the parent main-grid cold cell, or clause (b) the A5 COLD arm's own cell — **the components are withheld too, not only the share.** The row prints `not computable (A5 COLD arm majority-quarantined, k of n folds)` with the per-fold diagnostics remaining in `results/a5_decomposition.csv`.
> - **Why, in one sentence a reviewer will accept:** `ν = mse_cold_E − mse_warm_E` has `mse_cold_E` in its numerator, and for a majority-quarantined cold cell that mean is **withheld from the main table by G5**. Publishing a difference built on a mean we refuse to publish, in the same paper, is incoherent — and it would let the withheld quantity re-enter through the A5 table, which is exactly the side door § 8.4.2 clause (a) was written to close.
> - **This ruling changes published numbers: it removes three** (`davis/C1/M3_mlp`'s `ν`, `δ` and `T_E` from Table 6) **and adds none.** No conclusion depends on them: `davis/C1` is the marginal `n_units = 42` cell already restricted to exploratory language, and § 8.2.4 shows the Davis control is the weaker one for an unrelated reason, so the decomposition claim rests on KIBA either way (§ 8.4). `davis/C1/M1_deepdta` is **not** affected — condition 1 fails for it in 1 of 3 folds, so its share is suppressed while its components keep printing with the flag, which is precisely the first bullet above. The three per-arm booleans and the floor on `E(k)` go into `results/a5_decomposition.csv` (§ 8.5.5) as `arm_beats_constant_on_E_{cold,warm,full}` and `const_floor_E`.

### 8.5 A5 artefact specification (new in revision 2 — hand-off contract for `ml-engineer`)

`src/a5_control.py` **generates the manifests** (it is a split generator, so it obeys § 4.4: manifests are artefacts, training code only loads them) and the runner consumes them. **No matching parameter may be hard-coded**: every value below comes from the config file, and the resolved config is echoed into the manifest and into each `config.json`.

#### 8.5.1 File names

```
experiment/data/splits/
  davis_a5-C1_k3.json   davis_a5-C1_k3.audit.json
  davis_a5-C2_k3.json   davis_a5-C2_k3.audit.json
  kiba_a5-C1_k3.json    kiba_a5-C1_k3.audit.json
  kiba_a5-C2_k3.json    kiba_a5-C2_k3.audit.json
```

and § 4.4's manifest list is amended: the four `*_ctrl-C*_k3.json` files are replaced by these four `*_a5-C*_k3.json` files. `MANIFEST.sha256` is regenerated over all files.

#### 8.5.2 Configuration file — `experiment/configs/a5.json`

| Key | Default | Meaning / allowed values |
|---|---|---|
| `master_seed` | `20261205` | same master seed as the main splits |
| `n_folds` | `3` | parent cold folds used, taken in order `0..n_folds-1` |
| `controls` | `["C1","C2"]` | `C1` → parent `*_colddrug_k5.json`, group `drug_group`; `C2` → `*_coldtarget_k5.json`, group `target_group` |
| `parent_random_manifest` | `"{ds}_random_k5.json"` | source of the FULL arm and of `E(k)` |
| `eval_set_source` | `"intersect_random_test"` | `"intersect_random_test"` (default, makes the FULL arm free) \| `"random_subset_of_cold_test"` (then the FULL arm must be trained — **not budgeted**) |
| `eval_pairs_max` | `null` | `null` = use the whole intersection. An integer caps `|E(k)|` (seeded subsample); smaller `E` ⇒ smaller Davis pair deficit but wider CIs |
| `eval_pairs_min` | `500` | **abort** the fold if `|E(k)|` is below this |
| `val_set` | `"inherit_parent_cold_val"` | the only supported value in revision 2; keeps COLD and WARM validation identical |
| ~~`match_distinct_entities`~~ | — | **DELETED in revision 4 (E8).** It was an unimplemented duplicate of the mechanism that `match_train_pairs` already provides: `"allow_extra"` and `"off"` were accepted by a validator and then changed nothing (measured by the auditor: `arms.warm.n_distinct_group_entities` identical for all three legal values). Entity-count matching is **not** optional — it is the defining property of the control (§ 8.2.3) — and the one case where it is deliberately relaxed is reached through `match_train_pairs: "exact_by_extra_entities"`, which **is** implemented (`src/a5_control.py:294`). One mechanism, one key. |
| `match_other_side_coverage` | `"exact"` | filler selection is coverage-first; `"off"` only for debugging |
| `match_train_pairs` | `"subsample_both_arms"` | `"subsample_both_arms"` (recommended: both arms go to `N*`) \| `"exact_by_extra_entities"` (zero-cost Davis fallback, § 8.2.4 item 4) \| `"report_deficit"` (no matching — **forbidden for publication**, debug only) |
| `cold_arm_reuse_tolerance_frac` | `0.005` | if `1 − N*/N_parent ≤` this, the COLD arm reuses the main-grid cold run instead of retraining |
| `warm_seen_fraction` | `"all"` | `"all"` = all of `S(k)` is eligible for WARM training; a float `f` subsamples each evaluated entity's pairs to `f` of its observed pairs (e.g. `0.6857` to match the FULL arm's density) |
| `filler_selection` | `"coverage_then_lpt_degree"` | deterministic given the seed; must satisfy coverage first, then approach `N*` from above by descending degree |
| `settings` | `["M1","M2","M3","C1"]` | A5 settings; C2/C3 excluded by § 9.3 trim 3 |
| `stratify_subsample_on` | `["entity","y_bin"]` | the seeded subsample to `N*` keeps every entity present and preserves the y-bin histogram |
| ~~`tolerance_pp`~~ | — | **DELETED in revision 4 (E8) — the coordinator's instruction confirmed.** It has zero occurrences in `src/a5_control.py` because it is not an A5 parameter at all: it is § 4.2's tolerance for *pair-fraction balancing*, and A5 does no pair-fraction balancing (its fractions are fixed by `E(k)` and `V(k)`). Carrying it in `a5.json` advertised a knob that could never do anything. |
| `assert_identity` | `true` | fail the aggregation if `ν + δ − T_E` exceeds `1e-9` on any (cell, fold, setting) |

#### 8.5.3 Manifest schema

Top level: `dataset`, `regime` (`"A5"`), `control` (`"C1"`/`"C2"`), `grouping` (`"drug_group"`/`"target_group"`), `n_folds`, `n_pairs_dataset`, `parent_cold_manifest`, `parent_cold_manifest_sha256`, `parent_random_manifest`, `parent_random_manifest_sha256`, `config` (the fully resolved config dict), `env` (as in the existing manifests), `folds` (list).

Per entry of `folds`:

| Key | Content |
|---|---|
| `fold`, `parent_cold_fold`, `parent_random_fold` | integers (equal in revision 2) |
| `eval_pairs` | **`E(k)`** — the pair-index list every arm is scored on |
| `val_pairs` | **`V(k)`** — identical for COLD and WARM |
| `matched_train_pair_count` | `N*(k)` |
| `arms` | dict with keys `cold`, `warm`, `full` (below) |
| `matching` | dict of achieved values and booleans (below) |
| `seeds` | `{eval_subset, filler, subsample_cold, subsample_warm}` |

Each `arms.<name>` holds: `source` (`"train"` \| `"reuse_main_grid"`), `train_pairs` (list, or `null` when reused), `main_grid_selector` (`{manifest, regime, fold}`, or `null`), `n_train`, `n_distinct_group_entities`, `n_distinct_other_side_entities`, `group_entities` (ID list for the grouping side), and for `warm` additionally `filler_entities`, `seen_entities` (= `U_te(k)`) and `seen_fraction_per_entity` (`{min, median, max}`).

`matching` holds, per fold: `n_parent_train`, `n_eval`, `deficit_pairs`, `deficit_frac`, `PAIR_COUNT_MATCH_COLD_WARM_EXACT`, `ENTITY_COUNT_MATCH_COLD_WARM_EXACT`, `OTHER_SIDE_COVERAGE_MATCH_EXACT`, `VAL_SET_IDENTICAL`, `EVAL_SET_IDENTICAL`, `EVAL_DISJOINT_FROM_COLD_TRAIN`, `EVAL_DISJOINT_FROM_WARM_TRAIN`, `EVAL_DISJOINT_FROM_FULL_TRAIN`, `EVAL_SUBSET_OF_PARENT_COLD_TEST`, `EVAL_SUBSET_OF_RANDOM_TEST`, `WARM_CONTAINS_ALL_EVALUATED_ENTITIES`, `COLD_CONTAINS_NO_EVALUATED_ENTITY`, `ALL_CHECKS_PASS`. Any `false` among them **aborts the run** (§ 4.1 discipline); no run may proceed on a manifest whose `ALL_CHECKS_PASS` is not `true`. The honest-reporting rule stands: a flag that cannot be made `true` is written as `false` with the achieved number beside it, exactly as `dataset-curator` did — **it is never renamed or hidden**.

#### 8.5.4 Superseded files

`davis_ctrl-C1_k3.json`, `davis_ctrl-C2_k3.json`, `kiba_ctrl-C1_k3.json`, `kiba_ctrl-C2_k3.json` and their audits **stay on disk for the audit trail** but get a top-level `"SUPERSEDED_BY"` key naming the new file and a `"SUPERSEDED_REASON"` string pointing at this section. The runner must refuse any manifest carrying `SUPERSEDED_BY`.

#### 8.5.5 Aggregation contract

`src/aggregate.py` writes `results/a5_decomposition.csv` with one row per `(dataset, control, fold, setting)` and columns `mse_cold_E, mse_warm_E, mse_full_E, T_E, nu, delta, nu_share, identity_residual, n_eval, matched_train_pairs, deficit_frac, cold_arm_source, mse_cold_full_test, run_id_cold, run_id_warm, run_id_full`. `identity_residual` must be `< 1e-9`; `src/stats.py` attaches a grouped-bootstrap BCa interval to `ν` and `δ` (resampling unit = the grouping entity, § 7.1) and to `ν_share` when it is defined.

---

## 9. Runs, resources and time

### 9.0 Measured calibration and the re-estimate (new in revision 4)

#### 9.0.1 What was actually measured

| source | quantity | value |
|---|---|---|
| `results/parallel_calibration.json` + `runs/kiba_coldtarget_f0_M2_graphdta_…_MEASURE/train_log.csv` | KIBA **M2 GraphDTA**, `gin_hidden 128`, 5 layers, 81,089 train pairs | **8.26 s/epoch** overall; **7.91–8.08 s/epoch** steady state; 12.48 s first epoch (warm-up); `train_seconds = 132.08` over **16 epochs**; peak GPU util **73 %**; peak VRAM 1.65 GB |
| audit diagnostic run (KIBA random M3_mlp) | KIBA **M3 MLP** | 113 epochs in ≈ 150 s → **≈ 1.33 s/epoch** *(approximate: the exact log was in `tmp/diag/`, which has been deleted)* |
| audit diagnostic run (KIBA cold-target M3_mlp) | KIBA **M3 MLP** | 31 epochs in ≈ 40 s → **≈ 1.29 s/epoch** — independently consistent with the row above |

#### 9.0.2 The 8× discrepancy is an early-stopping artefact, not a speed discrepancy

```
measured steady-state rate, heaviest cell      :  8.0 s/epoch
protocol epoch budget                          :  150 epochs
implied full-length run cost                   :  150 × 8.0 s = 1,200 s = 20.0 min
§ 9.1 estimate for the same cell               :  18 min          → estimate was 11 % OPTIMISTIC
observed run                                   :  132 s  (16 epochs, killed at a fluke minimum, § 6.5)
```

The same check on the other measured setting: KIBA M3 at 150 epochs = `150 × 1.3 s ≈ 3.3 min` against § 9.1's **3 min** — again within ~10 %. **§ 9.1's per-run estimates are therefore validated where measurement exists, and no hours are recovered.** The 132 s cell was cheap because it failed; buying budget with it would mean budgeting for failed runs. And since § 6.4 lengthens trials and § 6.5 stops killing runs at epoch 16, **measured reality pushes the total up, not down**. This is stated here because the opposite assumption was the starting premise of this revision, and acting on it would have produced a budget that silently depends on models not learning.

#### 9.0.3 What is still unmeasured — a gate before any total is final

| cell class | status |
|---|---|
| KIBA M2, KIBA M3 | **measured** (§ 9.0.1) |
| **KIBA M1 (DeepDTA CNN)** | **unmeasured.** A character-CNN over 1,000 residues is not obviously cheaper or dearer than a 5-layer GIN. **I will not estimate it.** |
| **Davis — every setting** | **unmeasured.** Davis has 20,332 train pairs ≈ 25 % of KIBA's 81,089, but per-epoch cost is not linear in pairs (fixed per-epoch overhead, graph collate, cache behaviour), so scaling the KIBA rate by 4 is a guess, not an estimate. |
| C2 ligand-only, C3 target-only, Z1/Z2, RF | unmeasured; expected small, but unmeasured. |
| **realised ASHA saving** | **unmeasured.** The rung arithmetic in § 9.0.4 is a textbook calculation, not an observation. |

**Gate (hand-off to `ml-engineer`, ≈ 15 min GPU):** run **3 epochs** of every `(dataset × neural setting)` combination with `--time-only` (no checkpoint, no metrics, discard predictions) and write `seconds_per_epoch` — excluding epoch 1 — to `results/time_calibration.json`; **and** run **one complete HPO cell under the § 6.4 rules** (recommended: KIBA cold-target M2, the worst case) recording trials completed, trials pruned and total epochs consumed. **§ 9.2's totals may not be rewritten, and the researcher may not be asked to approve a number, until both exist.** Until then the figures in § 9.0.4 are explicitly labelled estimates.

#### 9.0.4 The five trims, ranked by soundness bought per GPU hour

The ranking principle: **a deeper search on a wrong objective buys nothing, so fixing *what* is optimised strictly dominates buying *more* of it.** That is why trim 1 is split in two and its two halves land at opposite ends of this list.

| rank | trim (§ 9.3) | what cancelling it buys | est. extra GPU h | verdict |
|---|---|---|---|---|
| **1** | **trim 1a — the 38-epoch trial cap** (not `B`) | The HPO objective becomes the quantity the paper reports. Without this, § 6's equal-budget claim is *equal and meaningless* (§ 6.4) and the paper's central comparison is indefensible. **Highest value per hour in the whole document.** | **+≈ 9 h** (est., `B = 12`, with ASHA) | **CANCEL — done, § 6.4** |
| **2** | **§ 6.5's missing epoch floor** (not one of the original five; a defect, not a trim) | Stops the protocol from manufacturing "collapse" out of unconverged runs. Costs ≈ 4 min per affected cell. | **+≈ 0.3 h** | **FIX — done, § 6.5** |
| **3** | **trim 2 — the KIBA 40 % HPO subsample** | Tuning stops being done at a different training-set size than the final run. Cheap once ASHA is in place. | **+≈ 1–2 h** (est.) | **CANCEL — done, E4** |
| **4** | **trim 3 — A5 at 3 folds instead of 5** | Fold-level variance for `ν` and `δ`. Real but secondary: § 8.2.5 already reports `T_E` on all 5 folds for free, and the primary inference for `ν` is the entity-level grouped bootstrap, not the 3 fold values. | +≈ 3.9 h | **KEEP the trim** — buys less per hour than ranks 1–3 |
| **5** | **trim 1b — `B = 12` instead of 20** | A deeper search. Worth little **until** rank 1 is fixed, and after it is fixed the marginal trial is the most expensive thing in the budget (each trial now costs up to a full run). | +≈ 6 h (est.) | **KEEP the trim** — and if the budget must shrink, cut `B` to 8 before giving back rank 1 |
| **6** | **trim 5 — no ensembling, no multi-seed-per-fold** | Initialisation variance, which § 4.3 argues is explicitly *not* this paper's question (fold-to-fold split variance is). | +≈ 2 h | **KEEP the trim** |
| — | trim 4 — the GraphDTA graph cache | Not a trim: § 9.3 already calls it a hard requirement. | — | keep as a requirement |

#### 9.0.5 The re-estimated total — explicitly an estimate, explicitly not approved

| block | revision 3 | **revision 4 estimate** | basis |
|---|---|---|---|
| Main grid (150 GPU runs) | 13.8 h | **≈ 13.8 h** (unchanged) | § 9.1 validated within ~11 % where measured (§ 9.0.2) |
| HPO, 432 trials | 5.5 h | **≈ 15 h** | § 6.4 full-length trials + ASHA. Worked example on the one fully measured setting: without pruning one KIBA M2 cell = `12 × 20.0 min = 4.0 h`, ×3 regimes = 12 h **for that setting alone**; with ASHA rungs 30/90/150 and `reduction_factor 3` the cell consumes ≈ `12×30 + 4×60 + 2×60 = 720` epochs instead of 1,800, i.e. **2.5×** less → ≈ 1.6 h/cell → ≈ 4.8 h for KIBA M2's three regimes. The remaining settings and all of Davis are **unmeasured** (§ 9.0.3); 15 h is the midpoint of what those rates plausibly give and **it is the number the § 9.0.3 gate must replace.** |
| A5 (54 GPU runs) | 5.8 h | **≈ 5.8 h** | unchanged (revision 3) |
| R6 calibration | 0.7 h | ≈ 0.7 h | unchanged |
| § 9.0.3 calibration gate | — | **+0.3 h** | 3 epochs × ~12 combinations + one HPO cell |
| **Total** | **25.8 h** | **≈ 35 h at `B = 12`** · **≈ 30 h at `B = 8`** | — |

**Against the 25.8 h the researcher approved on 2026-12-07 this is +9 h (+36 %) at `B = 12`, or +4 h (+16 %) at `B = 8`. Neither is approved. § 13 item 14 puts the three options to him**, and the honest summary of the trade is: *the extra hours buy the only thing that makes the central comparison publishable — an HPO objective that measures what the paper reports.* The alternative that costs nothing (keep the 38-epoch cap and disclose the 98-epoch measurement as a limitation) is also tabled there, and I recommend against it.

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

**HPO — 6 settings × 2 datasets × 3 regimes × 12 trials = 432 trials.** ~~Trials at 25 % epochs; KIBA trials on a 40 % training subsample.~~ **Revision 4: trials run the full 150-epoch budget with patience 15, a 30-epoch floor and an ASHA pruner, on the whole training subset (§ 6.4, E4). The per-trial costs in the table below are therefore obsolete — they are superseded by § 9.0.5 and must be recomputed from the § 9.0.3 calibration, not from this table.**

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

**A5 confound controls (revision 3, § 8.2) — WARM arm: 4 settings × 2 datasets × 2 controls × 3 folds = 48 runs; matched-COLD arm: Davis only, **6 fold-cells × 4 settings = 24 runs**; FULL arm and all KIBA COLD arms: 0 runs (re-analysis of saved predictions).**

| Dataset | Arm / setting | runs | min/run | subtotal |
|---|---|---|---|---|
| Davis | WARM M1 / M2 / M3 | 6 / 6 / 6 | 4 / 6 / 1 | 24 + 36 + 6 = 66 min |
| Davis | WARM C1 | 6 | 3 | *18 min CPU* |
| KIBA | WARM M1 / M2 / M3 | 6 / 6 / 6 | 15 / 18 / 3 | 90 + 108 + 18 = 216 min |
| KIBA | WARM C1 | 6 | 30 | *180 min CPU* |
| Davis | **matched-COLD** M1 / M2 / M3 — **all 6 Davis fold-cells** (cold-drug 0–2 + cold-target 0–2, § 8.2.4, revision 3) | 6 / 6 / 6 | 4 / 6 / 1 | 24 + 36 + 6 = **66 min** |
| Davis | matched-COLD C1 | 6 | 3 | *18 min CPU* |
| KIBA | COLD arm (all folds) + FULL arm (both datasets) | **0** | — | **free — restriction of `predictions.parquet` to `E(k)`** |
| **A5 GPU** | | **54 GPU runs** | | **348 min ≈ 5.8 h** |
| **A5 CPU** | | 18 RF runs | | 216 min ≈ 3.6 h (concurrent) |

**R6 calibration replication (§ 10) — M1 and M2 on the DeepDTA repository's own published 6-fold split, 1 run each, 2 datasets = 4 runs ≈ 43 min GPU.**

| Block | GPU runs | GPU hours |
|---|---|---|
| Main grid | 150 | 13.8 |
| HPO | (432 trials) | 5.5 |
| A5 confound controls (**revision 3**: 36 WARM + 18 matched-COLD) | 54 | **5.8** |
| R6 calibration | 4 | 0.7 |
| Noise-ceiling + A5 free arms (§ 2.5, § 8.2.1) | 0 | 0.0 |
| **Total** | **208 GPU runs + 432 HPO trials** | **≈ 25.8 GPU hours** |
| RF (CPU, concurrent) | **48 runs** + 72 trials | **≈ 19.6 CPU hours** (main grid 495 min + HPO 464 min + A5 216 min = 1,175 min; revision 2 also corrects the previous "≈ 16 CPU hours", which did not match its own sub-tables) |

**Revision 3 delta: +1.1 GPU h (+4.5 %) over the approved 24.7 h** — the 18 Davis matched-COLD GPU runs (66 min) that make the decomposition exact on **both** Davis regimes (§ 8.2.4). Revision 2 had estimated this at +0.73 h on the strength of a faulty capacity calculation. Options are in § 13 item 10. No other block changed.

### 9.3 Trimming already applied to stay near the 25 GPU-hour ceiling

*(Revision 3: with the A5 repair the total is 25.8 h, i.e. 0.8 h above the 25 h instruction ceiling and 1.1 h above the researcher-approved 24.7 h. The trims below are unchanged and still binding; the overrun and its zero-cost alternative are § 9.4 and § 13 item 10.)*

Stated explicitly, because every trim is a limitation to disclose:

1. **HPO trials cut from 20 to `B = 12` per cell** (−≈ 3.7 h). Still equal across all settings, so the equal-budget guarantee holds; the absolute search is shallower, and that is a stated limitation. *(Revision 4: `B = 12` is **kept**, but the other half of this trim — the 38-epoch trial cap — is **cancelled**; it was measured to rank configurations on the wrong quantity. See § 6.4 and the ranking in § 9.0.4.)*
2. ~~**KIBA HPO trials run on a 40 % training subsample** (−≈ 3 h), identical subsample for all settings.~~ **CANCELLED in revision 4 (E4):** with full-length trials the subsample would tune at a different training-set size than the final run uses. `tuning.kiba_train_subsample: 1.0`.
3. **A5 confound controls at 3 folds instead of 5, and for 4 of 6 settings** (−≈ 3.5 h). The single-view controls C2/C3 do not get A5; their novelty/diversity decomposition is left to the full paper. *(Revision 2: the shared-evaluation-set total `T_E` is nevertheless reported on all 5 folds, because the COLD and FULL arms are free there; only `ν` and `δ` are limited to 3 folds.)*
4. **GraphDTA on KIBA requires the molecular-graph cache and custom collate** to reach 18 min/run. Without that engineering it is ≈ 25 min/run and the total exceeds the cap by ≈ 1.8 h; the cache is therefore a **hard requirement**, not an optimisation.
5. **No ensembling, no 10-fold, no multi-seed-per-fold.** The optional 3-extra-seeds footnote (§ 4.3) is not in the budget.

### 9.4 Discrepancy with the locked budget — flagged, not silently absorbed

`profile.md` locks "≈ 90 runs × 10–15 min ≈ 15–20 GPU hours". The arithmetic behind 90 is **6 settings × 3 regimes × 5 repeats = 90 — which covers one dataset.** With both Davis and KIBA the main grid is necessarily **180** runs (150 on GPU, 30 on CPU). The *hour* estimate in the locked scope was close to right (main grid = 13.8 GPU h, inside the 15–20 h band); only the run count was under-stated, because RF, ligand-only and target-only runs are minutes each.

Total including HPO and the A5 controls is **≈ 24.7 GPU hours** — above the locked 15–20 h band and just inside the 25 h instruction ceiling. Options were put to the researcher in § 13 item 5 and **24.7 h was approved on 2026-12-05**.

> **Revision 4 (2026-12-08): superseded by § 9.0.5.** The approved 25.8 h was built on the 38-epoch trial cap and the 40 % KIBA subsample, both of which are now cancelled (§ 6.4, E4). The re-estimate is **≈ 35 h at `B = 12`** or **≈ 30 h at `B = 8`**, conditional on the § 9.0.3 calibration gate. The paragraph below is kept because it records what was approved and when.

**Revisions 2–3 (2026-12-07): the figure is now ≈ 25.8 GPU hours.** The +1.1 h is the Davis matched-COLD arm of § 8.2.4 (6 fold-cells × 11 min of GPU settings = 66 min); it is **not** covered by the 2026-12-05 approval and must be acknowledged (§ 13 item 10). Wall clock stays at **4–5 calendar days** at ~6 h/day of unattended batch time. If the researcher declines the overrun, the fallback at **exactly 24.7 h** is `match_train_pairs: "exact_by_extra_entities"` on Davis, whose cost is a diversity mismatch in the WARM arm (+3 drug groups on cold-drug; on cold-target the deficit is small enough that ~3–7 extra target groups suffice) and an anti-conservative bias on `ν` that must then be disclosed in the Results caption.

### 9.5 Wall clock and environment

- **Revision 3:** 25.8 GPU hours + ≈ 19.6 concurrent CPU hours → **4–5 calendar days at ~6 h/day of unattended batch time**, with the RF jobs scheduled alongside GPU jobs. The CPU side is now the longer of the two queues on paper, but it runs on 5 of 16 threads concurrently with the GPU queue (§ 10 R4), so the wall clock is still GPU-bound.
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

- `run-id = {dataset}_{regime}_f{fold}_{setting}_{YYYYMMDDHHMMSS}_{git7}`; for A5 runs `regime` is `a5-C1` / `a5-C2` and an `_{arm}` field (`cold` / `warm`) is inserted after the fold, so that `davis_a5-C1_f0_warm_M2_...` and `davis_a5-C1_f0_cold_M2_...` cannot be confused. `config.json` carries `a5_arm`, `a5_manifest_sha256`, `matched_train_pair_count` and, for reused arms, `reused_from_run_id`.
- **Seeds:** `seed = 1000 * fold + setting_index`, set for `random`, `numpy`, `torch`, `torch.cuda`, and the DataLoader generator. Recorded in `config.json`.
- **Determinism, stated honestly:** `cudnn.benchmark = True` is kept for speed, so GPU reductions are not bit-wise reproducible. **Splits, folds, feature encodings and the RF are exactly reproducible; neural runs are reproducible to within fold-level noise.** The paper will say this rather than claim bit-wise determinism. ⚠️ **Amended 2026-12-15 (revision 8a, K4): the second half of that sentence is an assertion** — "reproducible to within fold-level noise" was never measured, and conflating it with the printed fold-to-fold SD is forbidden (§ 10.3 item 3). ~~It is not measurable from anything on disk — no two runs in this study share a configuration. Wherever "within fold-level noise" would carry weight, the paper must instead say that **the magnitude of run-to-run variation was not measured in this study**.~~ **STRUCK 2026-12-16 (revision 8b, L1): measurably false. The study does possess repeats of one configuration under one training-code generation** — four complete ones (`rerun-archive-kiba-colddrug-M1-deepdta/stray-duplicates-84f435f/`, whose `config.json` differs from its published counterpart in exactly two keys, `git` and `run_id`, with nothing in the training path changed between the two commits; audit 6 C3 verified this key by key). **Run-to-run movement in this study reaches 0.012517 in test MSE** (`kiba/random` f1 `M1_deepdta`, 0.173195 → 0.185711 — **a cell that is itself the grid's one remaining § 10.1 D2 under-searched cell, 8 distinct configurations of 12; the two facts may not be stated apart, § 10.3a item 6a**) — ≈ 7 % of that cell's published mean and ≈ 4 × the fold-to-fold SD printed beside it — with the four measured differences +0.007154, −0.003681, +0.012517, +0.004536 and best epochs moving 122→98, 100→79, 138→85, 106→89. **Published as the study's measured bound by the researcher's decision of 2026-12-16** (`profile.md` § Researcher decisions, item 3). What that bound does and does not license, and the four reporting rules that are not optional, are in **§ 10.3**. The earlier measured instance — the two R6 invocations of `davis/M1_deepdta` diverging from **epoch 1**, `train_mse_first` 2.674657 vs 1.9835 — stands as corroboration of the *mechanism*, and § 10.2 item 10's refusal to extract a *magnitude* from that confounded pair also stands.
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
| **R6** | **Our re-implementations are simply weaker than the originals**, making any "collapse" claim unsafe | our random-split MSE is far from § 11's reference values | Pre-planned **calibration replication**: train M1 and M2 once per dataset on the DeepDTA release's **own published 6-fold split** and print the result beside the literature numbers. If we land in the right regime, the collapse claims rest on a credible implementation; if we do not, we report the gap honestly before interpreting anything else. **This table goes in the paper, not just in the supplement.** ⚠️ **Revision 8 (J1): the execution rule is re-specified in § 10.2 — fixed 150-epoch budget, early stopping disabled, publishers' untuned centres kept, all four runs re-run, both the old and the new figures printed.** The "4 runs, ≈ 43 min" estimate is superseded by § 10.2 item 7 |
| **R7** | **A split bug produces a suspiciously good cold-start result** | cold-start ≈ random for some setting | The § 4.1 assertions run before training and abort on violation; additionally the § 5.3 similarity distributions are inspected — a cold split whose test-drug NN-Tanimoto distribution looks like the random split's is a bug, not a finding |
| **R9** | **A5 matching is infeasible on a fold** (an assertion in § 8.5.3 cannot be made `true`) | `src/a5_control.py --dry-run` reports `PAIR_COUNT_MATCH_COLD_WARM_EXACT = false` on a fold where § 8.2.4 predicts `true`, or `|E(k)| < eval_pairs_min` | Order of fallbacks, all configurable and all requiring disclosure: (a) raise `cold_arm_reuse_tolerance_frac` only to a value that is *reported*; (b) switch that dataset to `match_train_pairs: "exact_by_extra_entities"` and name the diversity mismatch in the caption; (c) if `|E(k)|` is too small, set `eval_set_source: "random_subset_of_cold_test"` — which costs a trained FULL arm per cell (**+≈ 5 h GPU, not budgeted**) and must come back to the researcher. **What is never acceptable is reporting `ν` and `δ` from unmatched arms**: that is the defect revision 2 exists to remove |
| **R10** | **Two split generators write to `data/splits/`** (`src/data_splits.py` from `dataset-curator` vs `src/splits.py` from `ml-engineer`), silently breaking the "folds identical across all settings" guarantee of § 4.3 | both files exist; `data-card.md` § 9 flags the collision | **`src/data_splits.py` is authoritative** for the six main manifests and **`src/a5_control.py` is authoritative** for the four A5 manifests; `src/splits.py` must be deleted or renamed to `src/_unused_splits.py` before any training run, and `MANIFEST.sha256` must be verified at the start of every run (§ 4.4). This is an orchestrator-level decision recorded here so it is not lost |
| **R8** | **`experiment-auditor` rejects the pipeline** after the runs | audit finds leakage or an evaluation error | Mitigated structurally: splits are on-disk artefacts with checksums (§ 4.4), the operation order is fixed (§ 5.1), predictions are persisted so most re-analyses need no retraining (§ 9.6). A re-run of the full grid would cost ≈ 14 GPU h — budget one contingency re-run in the schedule |

### 10.1 Disclosed deviations in the executed tuning block (new in revision 6, written before the remaining blocks ran)

Recorded here, in the protocol document and committed before the A5 and deep blocks
started, so that it is a disclosure and not a post-hoc note. Measurements and scripts
are in `reports/checkpoint-1.md`; the researcher was shown the numbers and the option to
re-run, and chose to disclose and proceed.

**D1 — three mains failures during tuning.** The tuning block was interrupted by three
power cuts and restarted with `--blocks hpo`, which resumes per cell. ~~Of 42 studies, 3
carry a non-terminal trial row left by a dead process (2 × `RUNNING`, 1 × `FAIL`).~~
**SUPERSEDED 2026-12-23 (orchestrator, factual staleness, not a ruling): that census was
true when written and went stale when the contested cell was re-tuned (§ 10.1 D2), which
archived its study and with it one `RUNNING` row. Counted directly over all 42 live
`runs/hpo/*/study.db` on 2026-12-23: **279 `COMPLETE`, 225 `PRUNED`, 2 `RUNNING`, 1 `FAIL`
— three non-terminal rows in two studies**, `kiba/random M1_deepdta` holding the two
`RUNNING` and `kiba/coldtarget M2_graphdta` the `FAIL`. Corroborated independently in
`results/tables.md` Table 14, whose per-cell states reconcile with the 504 terminal trials
it already reports. The superseded figure survives in the archived study under
`rerun-archive-kiba-colddrug-M1-deepdta/`, and the manuscript's Methods states which
census it used and why the other exists. `structure.md` § 0 item 8 carried the same stale
figure and is corrected there too.**
Every one of those cells nevertheless holds **exactly 12 terminal trials**
(`COMPLETE` + `PRUNED`), so the § 6 equal-budget condition
`budget_equal = (complete + pruned) == B` is satisfied, and the interrupted parameter
vectors reappear among the terminal trials — the points were re-drawn and measured.
The failures are therefore **not configuration-dependent**: they do not truncate the
search space the way a memory-exhaustion failure would. Census: 277 `COMPLETE`,
227 `PRUNED`, 3 `RUNNING`, 1 `FAIL`.

**D2 — two DeepDTA studies searched fewer distinct configurations than the declared
budget; ONE OF THEM WAS RE-RUN AND IS DISCHARGED (updated 2026-12-16, revision 8a).**
Counting distinct parameter vectors among each cell's 12 terminal trials:

| cell | trials | distinct configurations |
|---|---|---|
| ~~`kiba_colddrug_M1_deepdta`~~ | ~~12~~ | ~~**9**~~ — **re-tuned 2026-12-14, now 12 of 12; no longer a D2 cell** |
| `kiba_random_M1_deepdta` | 12 | **8** — the only remaining D2 cell |
| all other 28 neural cells | 12 | 12 |
| the 12 RF cells (`C1a`, `C1b`) | 12 | 10–11 in 11 of 12 cells |

Across the grid: 504 terminal trials, **481** distinct configurations (was 478 before the
re-tuning).

**The re-run of `kiba_colddrug_M1_deepdta`, and why it was done.** Audit 5 found that this
cell carried two defects at once, both pushing toward this paper's own hypothesis: the
under-searched tuning recorded here, and a degenerate checkpoint selection — folds 1, 2
and 4 selected `best_epoch` 2, 2 and 3 of 30 with the training loss still falling, which
§ 8.4.1 criterion 2 misses because it is written `best_epoch == 1`. The cell produces
primary test #25, the largest RF-over-deep effect in the paper. The researcher was shown
both the re-run option (about 5 GPU h) and the alternative of keeping the number and
demoting the claim, and chose to re-run. Measured outcome:

| | superseded | re-run |
|---|---|---|
| distinct configurations | 9 of 12 | **12 of 12** |
| best validation MSE (tuning) | 0.431312 | **0.412575** |
| selected `n_filters` / `lr` | 128 / 1.608e-4 | 96 / 2.217e-4 |
| per-fold `best_epoch` | 34, **2**, **2**, 30, **3** | 65, 34, 55, 82, **3** |
| cell MSE | 0.519445 ± 0.036912 | **0.458963 ± 0.076731** |
| primary test #25 (M1 vs C1b) | +0.182275 | **+0.121790** [+0.107894, +0.136674] |

So about a third of the paper's largest effect was an artefact of our own under-searched
tuning. The effect survives (still Holm-rejected) at two thirds of its former size, and
one fold (4) still selects `best_epoch` 3 — reported as a diagnostic in the results, never
as grounds for dropping that fold, which § 8.4.1 G5 forbids. The superseded study and its
five runs are preserved under
`projects/dti-deep-learning/rerun-archive-kiba-colddrug-M1-deepdta/`, so the counts in the
struck row above remain independently checkable.

**The resume defect itself was NOT fixed**, deliberately: all 42 studies were tuned with
that code generation, and repairing it for one cell would make that cell the only one
tuned under different code — a worse inconsistency than the defect. The re-run therefore
used the same tuner; it was the absence of an interruption, not a code change, that
produced 12 distinct configurations. A later interruption could reproduce the defect, so
the distinct-configuration count is re-checked after any re-tuning (`analysis/s8_hpo_configs.py`).

Two distinct causes, which must not be conflated in the Methods:

*The RF duplicates are a property of the search space, not of the runs.* The RF grid
(§ 6) is small and discrete, so a TPE sampler re-proposes points within 12 draws. The
effect is the same in kind in every regime and dataset, so it favours no cell over
another and needs no correction.

*The two DeepDTA cells are a defect of the resume path.* Their duplicated trials are
consecutive pairs (#0/#4, #1/#5, #2/#6 in `kiba_colddrug_M1_deepdta`), which indicates
that on resume the sampler replayed its own early suggestions instead of advancing its
state by the number of trials already stored in the study. The two cells therefore
received a weaker search — 9 and 8 configurations — than the models they are compared
against in the same cells (`M2_graphdta`, `M3_mlp`: 12 each).

**Direction of the resulting bias, stated plainly.** A weaker hyperparameter search
understates `M1_deepdta`. The paper's thesis is that the advantage of the deep
architectures shrinks under cold-start evaluation. This artefact therefore pushes the
measured numbers **toward the paper's own hypothesis**, in 2 of the 6 cells in which
`M1_deepdta` appears — both of them KIBA cells, one of them a cold regime.

**Consequences for interpretation, binding on `results-analyst`:**

1. Any claim that `M1_deepdta` is beaten by a control or by another architecture **in
   `kiba/colddrug` or `kiba/random`** must carry this limitation in the same paragraph,
   not only in a limitations section.
2. `M1_deepdta` results from those two cells may not be used as the *sole* support for
   a cold-start claim. `kiba/coldtarget` — searched over 12 distinct configurations —
   and the Davis cells are unaffected and carry that weight.
3. The § 7.5 rank-stability analysis must report whether excluding the two affected
   cells changes the ranking conclusion.
4. The measured cost of removing the defect instead of disclosing it was **≈ 6 GPU h**
   against a 17.2 h remainder. That figure belongs in the disclosure, so a reader can
   judge the choice rather than guess at it.

**D3 — ASHA pruning fraction.** The budget assumed 0.2450, measured on one calibration
cell. The pooled value over all 42 real studies is **0.2972**, and it varies by regime
(random splits 0.355–0.363, cold splits 0.247–0.299: on random splits trials separate
late, so ASHA keeps more alive). This affected the *estimate* of the tuning block only,
which is now spent; it changes no result. It is recorded because § 9.0 quotes 0.2450.

### 10.2 The R6 comparability block — what it is, what broke, and the ruling (new in revision 8, J1)

**The defect, stated as a defect of this document and not of the run.** As executed, the
four R6 runs are compliant with every clause of this protocol: `max_epochs 150`,
`patience 15`, the § 6.5 floor of 30, best-validation checkpoint. KIBA `M2_graphdta`
stopped at epoch 38 having selected epoch 23 — i.e. patience fired 15 epochs after its
last improvement, exactly as specified — while the same architecture on our own KIBA
random folds runs **94–121 epochs with best epochs 79–106**. The run is therefore
*correct and useless*: it cannot discriminate "our GraphDTA re-implementation on KIBA is
weak" from "this one run stopped before it converged", which is the only question § 10
risk R6 asks it to answer. **What is missing is a convergence precondition on a
calibration row, and that omission is mine.** A validation-based stopping rule tuned for
a 5-fold grid, applied to a single untuned run on one fold, does not guarantee the
convergence that a calibration statement presupposes; nothing in revisions 1–7 required
it to.

**1. What R6 is comparable *in*, precisely.** § 11.3 item 3 grounds the comparability
claim on one thing and one thing only: *"it uses the publishers' own split files"*.
Nowhere does this document claim that R6 reproduces the publishers' **training
schedule** — and as executed it does not and never did: `src/calibrate_r6.py` spends one
of the five published training folds on validation (its docstring says so, and says the
paper must say so), and the epoch budget, patience, floor, batch size, AMP policy and
checkpoint rule are **ours**. R6 has always been *the publishers' splits + the
publishers' untuned hyperparameter centres + our training machinery*. Any ruling must
start from that fact rather than from the idea that a publishers' schedule is being
preserved and could be violated.

**2. Why substituting our HPO-selected configuration is refused.** This is the analyst's
proposal and it is the wrong fix, for a reason stronger than "it stops being a
comparability row":

- **It leaks model selection into the R6 test fold.** The `kiba_random_M2_graphdta` study
  selects on the **validation fold of our own random split**, which is a random subset of
  the same ~118k pairs. The published test fold is also a subset of those pairs, drawn
  independently of our folds, so the two **overlap**. Hyperparameters chosen on pairs that
  sit inside the evaluation set of the one row the paper calls "legitimately comparable to
  the literature" is precisely the defect class this paper exists to audit in others. The
  magnitude is small (hyperparameter-level, four parameters) but the objection is
  categorical, and a reviewer of an evaluation-integrity paper will raise it.
- **It changes the question.** "Our implementation, tuned by us, on their split" answers
  *can our code reach the published regime if we are allowed to tune*, not *is our
  untuned re-implementation of the published architecture in the right regime*. The second
  is the question risk R6 was written for; the first is answered already by the main grid.
- **It is the only option of the three whose direction is chosen to help us**, and it
  would be applied because one number came out badly. That is the definition of a
  result-driven protocol change.

`--use-hpo` stays in `src/calibrate_r6.py` as a debugging switch and **may not be used for
any published figure**; if it is ever run, the output is labelled a tuned replication, not
a calibration, and printed in the supplement only.

**3. Why "reproduce the publishers' own schedule" is refused as such.** Superficially this
is what comparability demands, and it is the option I came closest to adopting. Against
it:

- It would make two **unretrieved literature facts load-bearing for our protocol**: the
  epoch budget and stopping rule of Öztürk et al. 2018 and of Nguyen et al. 2021. Those
  must be read from the papers' own training-setup paragraphs —
  `[PUBLISHED-SCHEDULE-DEEPDTA: epochs, batch size, stopping rule — read from Öztürk et
  al. 2018 (10.1093/bioinformatics/bty593) "Experiments"/training setup]` and
  `[PUBLISHED-SCHEDULE-GRAPHDTA: epochs, batch size, stopping rule — read from Nguyen et
  al. 2021 (10.1093/bioinformatics/btaa921) training setup]`, both to be retrieved by
  `citation-verifier` — and § 11.2 already shows that this literature has not yielded even
  the **numbers** for GraphDTA on KIBA. Building a training path on facts we do not hold
  is worse than the problem.
- The two schedules differ from each other, so the four R6 runs would no longer share one
  rule, and the block would lose its internal comparability as the price of external
  comparability it cannot verify.
- It requires a **new, unaudited training path** in `src/train.py` (no floor, no patience,
  foreign batch size), five audit rounds after the last code review.

**4. The ruling.** All four R6 runs are re-run under one rule:

| element | R6 as executed (kept and still printed) | **R6 as ruled (revision 8)** |
|---|---|---|
| split files | publishers' `train_fold_setting1.txt` / `test_fold_setting1.txt` | **unchanged** |
| train / val / test | published folds 1–4 / published fold 5 / published test fold | **unchanged** |
| hyperparameters | publishers' untuned centres (`params_source = "default"`) | **unchanged** — `--use-hpo` forbidden for publication |
| epoch budget | `max_epochs = 150` | **`max_epochs = 150`, consumed in full** |
| early stopping | patience 15 after a 30-epoch floor | **disabled** (`training.early_stopping_patience` inoperative for the `r6` block only; the § 6.5 floor becomes moot) |
| checkpoint kept | best validation MSE | **unchanged** — best validation MSE over the whole 150 epochs |
| runs | 4 (1 fold each) | 4, re-run; see item 7 for the recommended strengthening |
| reporting | — | **both figure sets printed side by side**, with `best_epoch` and `epochs_run` in the same table |

**5. Why this is admissible although it was decided after seeing a result.** It is a
protocol change made with results in view, and the four admissibility questions of the
revision-8 preamble are answered as follows:

- **Trigger: mechanical, not outcome-dependent.** `epochs_run = 38`, `best_epoch = 23`,
  `train_mse_still_falling = true`, against 94–121/79–106 for the same architecture on our
  own folds. Not one of those is the *value* 0.5914612. § 6.5 declared this diagnostic
  class in advance, in its own closing sentence.
- **Applied to the whole class.** All four R6 runs, including the three that converged
  (Davis M1 44/59, Davis M2 85/100, KIBA M1 58/73) and whose current figures flatter the
  implementation. A rule applied only to the run that failed would be selection.
- ~~**Weakly dominant in convergence, so it cannot be a device.** The patience-stopped
  trajectory is a *prefix* of the fixed-budget trajectory under the same seed and the same
  best-on-validation selection rule, so the selected checkpoint's **validation** MSE can
  only be equal or lower. The change can only make a run more converged, never less, and
  it cannot be steered toward a convenient stopping point.~~ **WITHDRAWN — measured false,
  2026-12-15 (revision 8a, K1). `davis/M1_deepdta`'s best *validation* MSE got WORSE on the
  longer budget (0.225388 → 0.233038), which a prefix relation makes impossible.** The
  premise was wrong, not the arithmetic: with `training.cudnn_benchmark = True` (§ 9.6) two
  invocations of the same cell are **not the same trajectory**, and the two R6 invocations
  are measured to diverge from **epoch 1** (`train_mse_first` 2.674657 old vs 1.9835 new) —
  a difference no stopping rule can produce, since a stopping rule cannot reach backwards
  into epoch 1. No prefix argument can be made about these runs at all. **Replaced by the
  parameter-free argument below**, which does not depend on determinism.
- **No free parameter survives the change, so there is nothing left to steer** *(replaces
  the withdrawn leg; revision 8a, K1)*. The old rule had a parameter whose effect is exactly
  "where the run stops" (patience, plus the § 6.5 floor, plus wherever the validation curve
  happened to wobble). The new rule has **none**: the budget is fixed at `max_epochs = 150`,
  the value § 6.4 declared for **every** setting in the whole study on 2026-12-08, and the
  checkpoint rule is unchanged. There is no quantity a later reader could suspect of having
  been chosen to suit a number, which is a **stronger** anti-gaming property than weak
  dominance was, because it is a property of the rule rather than of the runs — it holds
  whether or not the hardware is deterministic. It is also verifiable: the rule was written
  into this document on 2026-12-14 and the four runs were executed afterwards.
- **It touches nothing pre-registered.** R6 appears nowhere in § 7.3.3, carries no
  p-value, consumes no α, and enters no table that feeds the 36 primary tests.
- **Nothing is replaced silently.** The four existing runs stay on disk and in the table
  beside the new ones — the § 8.5.3 honest-reporting rule ("a flag that cannot be made
  `true` is written as `false` with the achieved number beside it … never renamed or
  hidden"), applied to a row rather than a flag. The analyst's "cannot discriminate"
  sentence therefore survives as the verdict on the *old* row.

**6. Direction of the change — MEASURED, superseding the prediction (rewritten 2026-12-15,
revision 8a, K2).** Revision 8 predicted "downward (better), i.e. closer to the literature
regime". **The paper prints the measured direction, never the predicted one.** Measured
over all four runs:

| run | best epoch, old → new | best **val** MSE, old → new | **test** MSE, old → new | direction |
|---|---|---|---|---|
| davis `M1_deepdta` | 44 → 108 | 0.225388 → **0.233038** | 0.242675 → **0.255850** | **worse on both** |
| davis `M2_graphdta` | 85 → 142 | 0.285003 → 0.270262 | 0.325152 → 0.307697 | better |
| kiba `M1_deepdta` | 58 → 146 | 0.188486 → 0.178280 | 0.198710 → 0.195813 | better |
| kiba `M2_graphdta` | 23 → **146** | 0.610986 → **0.271411** | 0.591461 → **0.279019** | better, and by an order more than the rest |

**Three better, one worse — on validation as well as on test.** The prediction was right
for three of four and must not be stated as a property of the change. Three consequences,
all binding on the Methods:

1. **The substance of the ruling is vindicated and is a within-run fact.** KIBA GraphDTA's
   diagnosis (best epoch 23 of 38, training loss still falling) needed no cross-run
   comparison, and neither does its repair (best epoch 146 of 150, test MSE 0.279019, the
   same regime as the other three). The "cannot discriminate" verdict on the superseded row
   stands exactly as `results-analyst` wrote it.
2. **`davis/M1_deepdta` going backwards on a longer budget is itself a reportable
   diagnostic**, not an embarrassment to be smoothed over: it says that cell's validation
   curve is noisy enough that the selected checkpoint is unstable between invocations.
3. **Therefore the R6 row may not be read finely.** The run-to-run movement visible here
   (0.0132 on `davis/M1_deepdta` test MSE) is of the same order as the distances a reader
   would be tempted to interpret between our figures and the published ones. **The R6
   table licenses a statement about the *regime* — "our re-implementations land where the
   published models land" — and no statement about a ranking, a margin, or a third
   decimal.** That sentence belongs in the caption, not only in the limitations.

The admissibility of the change rests on its mechanical trigger, its class-wide scope and
its parameter-free rule (item 5), **not** on the direction of its outcome, and the Methods
must say so in those words.

**7. Strengthening the row from one run to five — specified, recommended, and subject to
the researcher's approval.** The audit's criticism of R6 has two halves; the ruling above
answers "unconverged" and leaves "single, untuned, one fold, one seed" standing. The
clean strengthening uses the publishers' **own** fold structure rather than inventing one:
**rotate which of the five published training folds serves as validation** (5 runs per
dataset × setting, train = the other four, test = the same published test fold every
time), and report **mean ± SD over the five rotations** plus the per-run `best_epoch` and
`epochs_run`. This measures exactly the run-to-run variability that produced this
question, and it removes the "single run" objection without introducing any
hyperparameter selected on overlapping data. Cost: **20 runs instead of 4** (≈ 20 min each
at the full 150-epoch budget ⇒ ≈ 6.7 GPU h, against ≈ 1.3 h for 4). Cost is explicitly not
a consideration for this project (`profile.md`; researcher's standing instruction that
correctness outranks time), but a 4 → 20 run change is a **scope and budget item**, and
by system rule 5 and § 13's discipline it is the researcher's decision, not mine.
**Recommendation: take it.** If it is refused, the four-run version of the ruling in item 4
stands and the Methods must say: *"each calibration figure is a single run on one
published fold at the published hyperparameter centre; it bounds the regime, it does not
estimate it."*

**8. What must be stated in the paper regardless of item 7.** (a) R6 shares the
publishers' **split files and hyperparameter centres**, not their training schedule, and
one of the five published training folds is spent on validation rather than selecting on
the test fold; (b) the figures are untuned; (c) the **literature side of the KIBA
GraphDTA comparison does not exist yet** — § 11.2 records GraphDTA on KIBA as
`not retrieved`, and it must be read from Nguyen et al. 2021 Table 2 by
`citation-verifier`
(~~`[LIT-GRAPHDTA-KIBA: MSE, CI — Nguyen et al. 2021, 10.1093/bioinformatics/btaa921,
Table 2]`~~ **— RETRIEVED 2026-12-19: MSE 0.147, Table 3 (GIN); the placeholder is
discharged**), so that row is literature-blocked independently of any re-run; (d) if, at the
full budget, KIBA GraphDTA still sits far from the published value once it is read, the
honest conclusion is the one risk R6 already prescribes — *"we report the gap honestly
before interpreting anything else"* — and every GraphDTA-on-KIBA claim in the main grid
then carries that calibration caveat in the same paragraph; (e) ~~as a cross-check, and
**not** as a substitute for R6, our own `kiba/random M2_graphdta` cell trains normally
(94–121 epochs, best 79–106, MSE 0.167–0.177), which is evidence that the implementation
is not structurally weak~~ — but it is measured on **our** split and § 11.3 item 1 forbids
reading it against any published number.

> **⚠️ Item 8(d)'s condition has TRIGGERED, and item 8(e) is WITHDRAWN (revision 8g, S10).**
> - **(d) triggered, and more widely than it anticipated.** It was written for a possible
>   KIBA-only failure; measured, GraphDTA diverges on **both** benchmarks — **6.29 ×** the
>   run-to-run movement on Davis and **10.55 ×** on KIBA (§ 11.5). The caveat it prescribes
>   therefore attaches to **every** GraphDTA claim in the grid, not only the KIBA ones, and
>   § 11.5 S3 enumerates the scope. The clause did its job: it fixed the response **before**
>   the number existed, so no choice was made after seeing it.
> - **(e) withdrawn, because once the comparator was retrieved the cross-check pointed the
>   other way.** I offered our own `kiba/random M2_graphdta` cell as evidence that the
>   implementation "is not structurally weak". Against the now-retrieved published values it
>   is **0.171278 vs 0.147 (+16.5 %)** on KIBA and **0.250850 vs 0.229 (+9.5 %)** on Davis —
>   tuned, full-data, and worse on both. It was always a non-comparable-split number
>   (§ 11.3 item 1 forbids reading it against a published figure, which is why the sentence
>   hedged) but it was **offered as reassurance**, and it is not reassurance. Struck rather
>   than reinterpreted: a clause written to comfort should not be rewritten to accuse.

**9. May the superseded and published rows be printed side by side? Yes — as provenance,
never as a comparison (new 2026-12-15, revision 8a, K3).** Revision 8 required both figure
sets in the table, on the honest-reporting ground that nothing may be replaced silently.
That requirement **stands**, but its status has to be stated or a reader will take the pair
for something it is not:

- **It is not an ablation of the stopping rule.** The two sets differ in **two** factors at
  once — the stopping rule *and* the trajectory realisation (§ 9.6; measured divergence
  from epoch 1) — so every per-run difference in the item-6 table is a confounded sum of
  the two, with **n = 1 per condition**. Not one of those eight numbers supports a
  statement of the form "the fixed budget improves/worsens the result by X".
- **It is not a measurement of run-to-run variance either**, for the same reason in
  reverse: the stopping rule is not held fixed. See item 10.
- **What it is:** the audit trail required by system rule 2 and by § 8.5.3's
  honest-reporting discipline — the record of what stood in `results/r6_calibration.json`
  before this ruling and what stands there after it. The **published calibration figures
  are the fixed-budget runs**; the patience-stopped runs are superseded provenance, kept on
  disk and printed so that no reader has to take the swap on trust.

**Required caption, and it may not be paraphrased into something weaker:** *"Published R6
figures are the fixed-budget runs (150 epochs, early stopping disabled, publishers' split
files and untuned hyperparameter centres). The superseded patience-stopped runs of
2026-12-13 are shown for provenance only. The two sets are **not** a controlled comparison
of stopping rules: they differ in the stopping rule and in the trajectory realisation
(`cudnn.benchmark = True`; the two invocations of `davis/M1_deepdta` diverge from epoch 1,
training MSE 2.6747 vs 1.9835), and each condition has n = 1. No difference between a
superseded and a published figure may be attributed to the stopping rule."*

**10. Does non-bit-wise reproducibility need a disclosure beyond § 9? The clause exists and
is correct in kind; revision 8a adds the measured instance and one honest limit (K4).**
The clause is **§ 9.6, bullet "Determinism, stated honestly"**: *"`cudnn.benchmark = True`
is kept for speed, so GPU reductions are not bit-wise reproducible. Splits, folds, feature
encodings and the RF are exactly reproducible; neural runs are reproducible to within
fold-level noise."* Nothing in it is contradicted by what was measured, and no new clause is
needed. Two amendments only, both of which make it weaker rather than stronger:

- ~~**Its second half was an assertion and remains unquantified.** "Reproducible to within
  fold-level noise" was never measured and **cannot** be measured from anything on disk:
  **no two runs in this study share a configuration.** The two R6 invocations differ in
  stopping rule; the superseded `kiba/colddrug M1_deepdta` runs differ in hyperparameters
  (`n_filters` 128 → 96). So the magnitude of pure run-to-run variation is **unknown in this
  study**, and the Methods must say "unknown", not "within fold-level noise", wherever that
  phrase would carry weight.~~ **STRUCK 2026-12-16 (revision 8b, L1).** The claim
  "no two runs in this study share a configuration" is **false**: I checked the two cases I
  knew of and inferred a universal from them, which is the same mistake in kind as revision
  8a's prefix argument — a confident negative about the artefacts, asserted without
  enumerating them. Four clean repeats were on disk, outside `runs/`, when I wrote it.
  **The magnitude is measured and published** (§ 9.6; § 10.3), and the Methods says the
  measured bound, never "unknown".
- **The coordinator's framing needs one correction, in our own favour's opposite
  direction.** The 0.242675 vs 0.255850 pair is **not** a measured instance of
  nondeterminism: it confounds nondeterminism with the budget change. What *is* clean
  evidence is the **epoch-1 divergence** (`train_mse_first` 2.674657 vs 1.9835, ≈ 35 %
  relative), because no stopping rule can alter epoch 1. That is the instance to cite, and
  it is a strong one — it shows the divergence begins immediately and is not a late
  accumulation.
- **No claim may be made from the pair.** Specifically: we may not say how much of the
  0.0132 is the budget and how much is the trajectory, and we may not re-run to find out —
  the researcher has fixed R6 at four runs, and a deterministic re-run would be a further
  protocol change made after seeing a result, which is the thing revision 8 is at pains to
  constrain. **The design already names the instrument that would measure it** — § 4.3's
  optional "3 extra seeds for M1 and M2 on fold 1 only" footnote, removed by § 9.3 trim 5
  — and reinstating it is the researcher's call, is **not** required by this ruling, and
  would answer a different question (initialisation variance on the main grid, not R6).
  ~~Until then the honest sentence is: *"neural runs are not bit-wise reproducible
  (`cudnn.benchmark = True`); the magnitude of run-to-run variation was not measured in this
  study, and the one available repeat of a cell confounds it with a change of stopping
  rule."*~~ **STRUCK 2026-12-16 (revision 8b, L1) — replaced by § 10.3's mandatory wording.**
  What survives from this item, and only this: **the R6 pair still licenses no magnitude**,
  because it still confounds the stopping rule with the trajectory. The magnitude now comes
  from the four clean repeats of § 10.3, which hold the configuration fixed.

### 10.3 Measured run-to-run variation — the four accidental repeats, and the only ways they may be used (new in revision 8b, L2–L5)

**Status.** Four complete repeat runs of published `kiba/random` cells exist in
`rerun-archive-kiba-colddrug-M1-deepdta/stray-duplicates-84f435f/`, produced on 2026-12-14
when the G5 commit moved `HEAD`, `aggregate.cell_is_done` declared every deep run stale, and
`--blocks kiba_deep` began retraining a finished cell; the operator stopped it and archived
what it had produced so the grid kept one run per cell, and the resume defect was fixed in
`4ce70b5`. Full record and provenance: `rerun-archive-kiba-colddrug-M1-deepdta/PROVENANCE.md`.
Audit 6 (C3) verified key by key that each repeat's `config.json` differs from its published
counterpart in exactly two keys (`git`, `run_id`), that `env.json` differs only in
`timestamp`, and that `git diff e7f323a 84f435f` touches nothing in the training path.
**The researcher decided on 2026-12-16 to publish them as the study's measured bound**
(`profile.md` § Researcher decisions, item 3). This section is the protocol for doing that.

| cell (fold) | published test MSE | repeat | difference | best epoch pub → repeat |
|---|---|---|---|---|
| `kiba/random` f0 `M1_deepdta` | 0.173375 | 0.180529 | **+0.007154** | 122 → 98 |
| `kiba/random` f0 `M2_graphdta` | 0.168214 | 0.164533 | −0.003681 | 100 → 79 |
| `kiba/random` f1 `M1_deepdta` | 0.173195 | 0.185711 | **+0.012517** | 138 → 85 |
| ⚠️ | \<— **this is the pair the whole bound rests on, and its cell is the grid's one remaining § 10.1 D2 under-searched cell (8 distinct configurations of 12, verified here from `runs/hpo/kiba_random_M1_deepdta/study.db`). The two facts must never be printed apart: see § 10.3a item 6a** | | | |
| `kiba/random` f1 `M2_graphdta` | 0.173873 | 0.178408 | +0.004536 | 106 → 89 |

**1. What these four pairs license — and the word "bound" has to be pinned, because it is
the one thing a reader will take too far.** They are an accidental, unplanned sample:
**n = 4 pairs, one dataset, one regime, two architectures, two folds, zero design.** They
license exactly one statement:

> **Run-to-run movement under `cudnn.benchmark = True`, at a fixed configuration, fixed
> seed and fixed code generation, *reaches* 0.0125 in test MSE on these cells — ≈ 7 % of the
> cell mean and ≈ 4 × the fold-to-fold SD printed beside it.**

**"Reaches", not "does not exceed".** Four observations can demonstrate that a magnitude is
attained; they cannot cap it. The bound is therefore a **demonstrated lower bound on the
magnitude** of run-to-run variation, and any sentence implying an upper bound — "variation
is at most 0.0125", "within ±0.0125" — is **forbidden**. A reader must be able to see that
the true worst case may be larger and that nothing here estimates it.

**2. What they forbid, explicitly.** No mean of the four differences. No SD, no standard
error, no confidence interval, no "±" anywhere. No `√n` reduction argument for the
five-fold cell means (we have no distribution, and four accidental pairs do not license
variance algebra). **No extrapolation** to Davis, to the cold regimes, to `M3_mlp`, or to
the RF and analytic settings — the RF is exactly reproducible (§ 9.6) and the cold regimes
have smaller evaluation sets and noisier validation curves, so if anything they are the
*more* exposed, which is a reason for silence and not for a quiet assumption of similarity.

**3. The fold-to-fold SD is not this quantity, and may never be offered as it.** The ± SD
printed beside every cell mean is **split variance across five folds of one run each** —
§ 4.3 defines it in exactly those words ("the reported SD is fold-to-fold = split-identity
variance … not initialisation noise") and says of Davis cold-drug specifically that it "is
dominated by *which* 14 drugs happened to land in test". Run-to-run variation is a
*different* source, measured here at ≈ 4 × that SD **on the one cell where both were
measured**. The two do not substitute for one another in either direction, and the Methods
must say so in one sentence where the SD is defined. This discharges the analyst's own
hostile-reviewer item 6, which previously had to be conceded.

> **The "≈ 4 ×" is a descriptive comparison, not a conversion factor (revision 8c, N1).**
> It exists to tell a reader that run-to-run movement is *larger than the SD we print*. It
> is **not** a measured relationship between the two quantities and may not be used to carry
> the bound to any other cell — see item 4. Printing "4 × SD" and "7 % of the mean" side by
> side was my wording in revision 8b and it was wrong: they are not two views of one
> transport, they are two different unproven assumptions that happened to coincide on the
> cell the bound was measured from, because the 4 × was *derived from that cell's own SD*.

**4. Whether a difference of this order may be interpreted — ruling, and it binds the
primary tests (this supersedes and strengthens § 10.2 item 6's R6-only reading limit).**
The § 7.1 grouped bootstrap resamples **evaluation units**. It is blind to training-run
variability by construction, so the published BCa intervals contain **one** source of
uncertainty and not the other, and the two are independent. Therefore:

- **A difference whose magnitude is of the order of the measured movement may not be
  interpreted as a difference between settings, even when its bootstrap interval excludes
  zero and Holm rejects.** An interval that excludes zero establishes that the *fitted
  models we happen to have* differ on the evaluation units; it does not establish that a
  re-run would reproduce the sign.
- **Operationalised, with no new runs and no new instrument:** `results-analyst` must print,
  for **every** one of the 36 primary tests, the effect magnitude **as a multiple of the
  measured run-to-run movement**, and must flag every test whose multiple is **below 3**.
  Flagged tests keep their numbers and lose their adjectives: they are reported as
  "within the range of our measured run-to-run variation" and may not carry a
  directional claim in the abstract, the conclusions, or any figure annotation. Candidates
  visible in the current tables that must be checked first are `kiba/coldtarget`
  `M2_graphdta` vs `C2_ligand_only` (+0.025309, BH-only), `M1_deepdta` vs `C1b` (−0.021796)
  and `M2_graphdta` vs `C1b` (+0.022428) — the last two are already called *comparable*, so
  for them this only adds a reason.
- **Because the bound is in MSE units it may not be carried across datasets** (§ 7.2.1).
  ~~The transportable forms are the two scale-free ones: **≈ 7 % of the cell mean** and
  **≈ 4 × the printed fold-to-fold SD**. Davis comparisons must use those, never 0.0125.~~
  **STRUCK 2026-12-16 (revision 8c, N1–N2): there is no admissible numerical transport to
  Davis, and the SD-multiple form is withdrawn outright. See § 10.3a.**
- **Against the literature, the same limit applies and harder.** § 11.3 item 1 already
  forbids treating § 11.1 as a leaderboard; § 10.2 item 6 already forbids reading R6 to a
  third decimal. With the clean bound in hand the wording is now uniform across both:
  **our figures support statements about the regime a model is in, and no statement about a
  margin, a ranking, or a third decimal.**

**5. The selection asymmetry — must be disclosed with the measurement, and it makes the
bound one-sided in practice (L3).** In all four pairs the **kept** (published) run is the
better one on validation; on test it is better in three of four. The paper must state, in
this order and without softening:

1. **Which run was kept and on what basis:** the published run is the original
   2026-12-12/13 sweep; the repeats produced by the unintended retraining were archived.
   **Provenance, not value, decided**, and that basis was fixed and stated before any of the
   eight numbers was compared (`PROVENANCE.md`; audit 6 confirmed the sequence).
2. **The asymmetry itself**: 4 of 4 on validation.
3. **Its weight, quantified so the reader is neither alarmed nor reassured by rhetoric:**
   under a no-difference null, four independent pairs falling the same way has probability
   1/8 two-sided — *this is arithmetic, not evidence of integrity.* The asymmetry is
   therefore consistent with chance and **equally consistent with a mild favourable
   selection; the data cannot separate them**, and the paper says exactly that.
4. **The consequence, which is not symmetric:** because the published grid may be the
   favourable draw, the movement must be reported as *"the published figures may be
   optimistic by up to the measured amount"* and **never as a symmetric ± error bar**. No
   figure may draw this bound as a two-sided whisker.
5. **The sensitivity analysis that converts the worry into a measurement, and it is
   required, zero-GPU:** `results-analyst` recomputes the two affected cell means with
   **all four** repeats substituted for their published counterparts (a complete, pre-specified
   swap — never a per-run choice) from the archived `metrics.json` files, and reports how the
   two cell means and any affected primary test move. Reported as a sensitivity only; the
   published numbers remain the original sweep.

**6. The aborted shells — named in the paper, but in the census, not in any results table
(L4).** Two directories in the archive are aborted shells of one fold-2 `kiba/random`
`M1_deepdta` attempt (one killed by a power cut, one by the operator stopping the unintended
retraining) and hold **no `config.json` and no `metrics.json`**; three further shells in
`runs/` (`kiba_a5-C2_f2_warm_M2_graphdta`, `kiba_coldtarget_f2_M1_deepdta`,
`kiba_random_f1_M2_graphdta`, `stdout.log` only, each re-run successfully) are the same
thing inside the live grid. **They measure nothing, so they enter no table of results.**
They must nevertheless be **named in the paper** — in the run census / Data & Code
Availability statement or the supplement, one line each — for a reason that has nothing to
do with their content: the directory count in the release must reconcile. A reader who
counts directories must be able to account for every one as *complete published run*,
*archived superseded run*, *archived repeat*, or *aborted shell*. An unexplained folder in a
release is a reviewer's free hypothesis.

**7. Table 12's integrity line must be re-scoped (audit 6 C3 (d)).** *"duplicate (cell,
fold) runs: 0"* is true of `runs/` and **only** of `runs/`, because the aggregator counts
inside that directory and the repeats were moved out. As printed it is a check that cannot
fail on the thing a reader will take it to cover — the same defect class as the vacuous
trial census corrected in `checkpoint-1.md`. It must read as a statement about `runs/`, with
explicit lines for the archived repeats and the aborted shells.

**8. Does this discharge § 4.3's trimmed "3 extra seeds on fold 1" footnote? No — and I am
not proposing it (L5).** The researcher has twice declined extra runs and none is proposed
here. But the bound does **not** retire the footnote, for a reason that matters to the
limitation's wording: the two quantities are different. What the four repeats measure is
**same-seed non-determinism** — identical seed, identical configuration, divergent GPU
reductions. What the seeds footnote would measure is **initialisation variance**, a
*deliberately larger* perturbation. Same-seed non-determinism is therefore a **lower bound on
seed-to-seed variation as well**, which makes the limitation stronger rather than weaker and
is the honest way to put it: *"we measure the smaller of the two quantities a reader might
have in mind, and it already reaches four times the SD we print."* The footnote stays
trimmed and formally available (§ 9.3 trim 5); nothing in this design requires it.
**Revision 8c adds one consequence of that asymmetry:** because same-seed non-determinism is
the *smaller* perturbation, a cell in which it is unmeasured is not a cell in which it is
small — which is the whole of § 10.3a.

### 10.3a Which cells the bound applies to — ruling on the Davis transport (new in revision 8c, N1–N4)

**The question.** § 10.3 item 4 named two scale-free forms for carrying the bound off the
cell it was measured on and did not rank them. On `kiba/random` they agree **by
construction** — the "≈ 4 ×" was computed *from that cell's own SD* — and on the Davis cold
cells they diverge by roughly an order of magnitude. `results-analyst` implemented the
conservative reading (print both, let the smaller decide) and referred the choice up rather
than letting it stand. Measured consequence: **14 of Davis's 18 primary tests flagged under
the SD form, 2 under the fraction-of-mean form.** No estimate, interval, Holm or BH decision
changes either way — only which Davis rows may carry a directional adjective.

**1. The SD-multiple transport is withdrawn outright, and it is not merely the stricter of
two defensible options — it is invalid (N1).** The coordinator's reading was offered to be
tested rather than adopted; **it survives testing, and this document had already said so
twice before I contradicted it:**

- **§ 4.3 defines the printed SD as split-identity variance**, in those words, and says of
  Davis cold-drug *in advance of any run* that its variance "is dominated by **which** 14
  drugs happened to land in test". So on exactly the cells where the two transports diverge,
  the SD is known — pre-registered as known — to be measuring something that is **not a
  run-to-run quantity at all**.
- **§ 10.3 item 3 forbids substituting the two "in either direction".** Using a multiple of
  the SD as the carrier of the run-to-run bound is that substitution, in the forbidden
  direction, one item later in the same section. That is my error, not the analyst's.
- **It double-counts.** § 7.1's grouped bootstrap resamples the **grouping entities**
  (drugs for cold-drug, targets for cold-target), so split-identity variance is **already
  inside** the published BCa intervals. A limit built from the SD would charge that source
  twice, while the source the limit exists for — training-run variability — would still be
  uncharged.
- **And it is refuted by arithmetic.** On `davis/colddrug M3_mlp` (0.753119 ± 0.153676) the
  SD form gives a "noise limit" of **4 × 0.153676 = 0.614704 MSE** against ~~**7 % of the mean
  = 0.052718**, an 11.7-fold disagreement~~ **the fractional form's 0.049627 under the
  convention pinned in item 6 — a 12.4-fold disagreement** *(corrected in revision 8d, P1:
  0.052718 used a third, looser convention — 7 % of the setting's **own** cell mean — and is
  superseded; the refutation is marginally stronger under the pinned one)*. A limit of
  0.6147 on a cell whose mean is 0.7531
  and whose constant-predictor floor is 0.806604 declares that **nothing on Davis cold-drug
  is measurable at all — including the cold-start collapse that is the subject of the
  paper**, whose own effects in that cell run +0.081 to +0.121. A criterion that erases its
  own object is not conservative; it is broken.

**So the coordinator's warning is upheld in full: a limit that silences 14 of 18 tests on a
mistaken transport is not caution, it is error in the costly direction.** It is retained in
the document only as the descriptive sentence of item 3, scoped to the cell it was measured
on.

**2. But the fraction-of-mean form does not inherit the role by default — no numerical
transport to Davis is admissible (N2).** Testing the second form on its own merits: it
assumes the movement scales with the MSE level. That is exactly right for a **change of
label units** (rescale labels by *c* and both MSE and its movement scale by *c²*), and
Davis pKd (5.0–10.8) versus KIBA score (0.0–17.2) is partly such a change. It is
**unsupported for everything else that differs**, and three things differ at once:

- **Dataset** — Davis carries 69.64 % of its mass censored at pKd 5 (§ 11.0), a label
  distribution with no KIBA analogue.
- **Regime** — the bound was measured on `random` only; § 10.3 item 2 already forbids
  extrapolating it to the cold regimes.
- **Mechanism, and this is the decisive one — there is positive evidence against transport,
  not merely an absence of evidence.** The movement was produced by *checkpoint-selection
  instability in long training*: the four repeats selected best epochs 122→98, 100→79,
  138→85, 106→89, i.e. optima deep in a 150-epoch budget. Davis cold cells are in a
  different regime entirely: § 6.5 (revision 7) measured **all five `davis/coldtarget
  M3_mlp` folds stopping at exactly the 30-epoch floor with best epochs 5–14**, and audit 6's
  convergence census counts **25 runs grid-wide stopped at the floor and 6 selecting a
  checkpoint inside the first five epochs**. A cell whose optimum is at epoch 5–14 of 30 has
  neither the trajectory length nor the flat late-stage validation surface that generated the
  measured movement. The mechanism does not obviously carry, and nothing on disk says
  whether what replaces it is larger or smaller.

Three simultaneous extrapolations, one of them against measured evidence, is the same
extrapolation § 10.3 item 2 forbids — wearing different units, exactly as the coordinator
suspected.

**3. Ruling.**

| cells | run-to-run limit |
|---|---|
| **`kiba/random`** (the measured dataset **and** regime) | the **numerical** limit of § 10.3 item 4 applies: effect magnitude printed as a multiple of 0.012517, tests below 3 × flagged |
| **every other cell** — both Davis regimes, both KIBA cold regimes, all A5 rows, R6 | **no numerical limit, in any transported form.** A **stated qualitative limitation** applies instead, with the three requirements of item 4 below |

The `kiba/colddrug` rows the paper leans on are unaffected in substance: they stand at
**9.7 ×, 6.7 × and 5.3 ×** the measured movement and would clear any threshold in this
family; they now carry the qualitative limitation rather than a multiple, which is weaker
language for the same conclusion. **`kiba/random` keeps the numerical form because it is the
only place the quantity was measured — and the honest observation is that the flag has
almost no work to do there, which is itself informative: the cells where we can police this
are not the cells where it would bite.**

**4. What the qualitative limitation requires, so that "no number" does not become "no
constraint" (N3).** On every cell outside `kiba/random`, each primary test that carries a
directional claim must carry all three of these:

1. **The sentence, in the same paragraph as the claim, not in a limitations section:**
   *"Run-to-run variation was measured only on `kiba/random`, where it reaches 7 % of the
   cell mean; on this cell it is unmeasured and may be larger or smaller."* An unmeasured
   quantity is not a small one (§ 10.3 item 8).
2. **Per-fold sign consistency printed beside the effect** — how many of the five folds agree
   in sign with the pooled estimate. This is **measured on the cell in question** and costs no
   GPU (it is already in `per_fold.csv`). For Davis cold-drug it also discharges § 10 R5's
   standing requirement to show all five fold values. ~~…and is the honest replacement for a
   transported threshold: it answers "is this effect a property of the cell or of one or two
   folds?" without pretending to bound a quantity we did not measure.~~
   **RESCOPED 2026-12-18 (revision 8e, Q4): it is a disclosure, not a gate, and the census
   says so.** Computed here over all 18 Davis primary tests: **14 at 5/5, 3 at 4/5, 1 at
   2/5** — and the single 2/5 row is `davis/random M3_mlp` vs `C1b` (−0.000893, p = 0.8185),
   **a null already reported as comparable**, while **none of the three 4/5 rows is
   Holm-rejected** and **every Holm-rejected Davis test is 5/5**. So sign consistency
   **removes no Davis adjective that would otherwise be claimed**, and calling it "the honest
   replacement for a transported threshold" overstated its discriminating power — on this
   grid it is a *corroboration* that the rejected effects are not fold artefacts, which is
   worth printing and is not a constraint. Audit 7 D is right; the census must be printed
   with the claim, so a reader can see it has no teeth here rather than inferring that it has.
3. **The cell's own measured limitations, where they exist** — and on Davis they exist in
   **one of the three cells only.** ~~and on Davis they are: `davis/colddrug` has 68
   resampling units, and audit 6 M4 found that all six published settings' pooled BCa upper
   ends cross the constant-predictor floor 0.806604.~~ **RESCOPED 2026-12-18 (revision 8e,
   Q4):**

   | Davis cell | resampling units (recomputed from `stats.csv`) | settings whose pooled BCa upper end crosses the floor (audit 6 M4) | is this a constraint? |
   |---|---|---|---|
   | `davis/colddrug` | **68** | **6 of 6**, floor 0.806604 | **yes — a real gate.** Verified in pattern here: every published setting's mean + 1 SD reaches or exceeds the floor (e.g. `M3_mlp` 0.753119 ± 0.153676, `C1b` 0.632602 ± 0.161951) |
   | `davis/coldtarget` | **379** | **0 of 6**, floor 0.801365 | **no** — the best setting sits **0.349538 below** its floor (`M1_deepdta` 0.451827) and even `M3_mlp` 0.617017 is 0.184 below |
   | `davis/random` | **30,056** | **0 of 7**, floor 0.800493 | **no** — the weakest published setting (`C3_target_only` 0.723666 ± 0.008195) is still **0.076827 below** its floor |

   **So "the strictness on Davis is carried by facts measured on Davis" is true of
   `davis/colddrug` and false of the other two cells**, where item 3 supplies a disclosure
   and not a gate. That is the honest scope, and the Methods must state it in those terms
   rather than implying a uniform Davis constraint.

**No criterion of the form "effect < 1 SD ⇒ no adjective" is adopted**, for the
double-counting reason in item 1: the grouped bootstrap already prices split-identity
variance into the interval, so a second SD-based gate would charge one source twice and the
intended source not at all.

**4a. The one restored Davis claim that is unsafe on every convention — named here because
it must not be left to be discovered (new in revision 8e, Q3).** Of the 14 Davis tests this
ruling restores, **only 8 are Holm-rejected**, so only 8 were carrying an adjective that the
flag would have removed. **Seven of those eight are safe by a wide margin — recomputed here,
they run 4.34 × to 16.13 × the raw measured movement and clear 3 × on every one of the four
conventions.** The eighth does not:

> **`davis/coldtarget` `M3_mlp` vs `C2_ligand_only` — ΔMSE −0.036339 [−0.059852, −0.020509],
> Holm-rejected, sign consistency 5/5, and 2.90 × the raw movement, 0.80 × fractional,
> 0.20 × / 0.18 × on the two SD forms. It is below 3 × on *every* convention, including the
> untransported one.**

Three things make this the single most consequential row in the section, and all three must
appear in the Methods beside it:

1. **It is below the limit even where the limit has authority.** The untransported
   convention needs no transport argument at all; it is the one form that is not an
   extrapolation in units, and this row fails it.
2. **It is, by § 7.3.2, the family's only strictly interpretable single-factor ablation**
   (`M3` vs `C2_ligand_only`: identical drug features, identical learner family, target view
   deleted) — so it is not a peripheral row, it is the one the design singled out as the
   cleanest comparison in the whole primary family.
3. **It carries the cold-target shortcut claim**, i.e. the RQ3 reading for `davis/coldtarget`.

**Ruling: this row is reported with its magnitude, its interval, its 5/5 sign consistency
*and* the sentence that it lies within the only run-to-run movement this study measured.** It
may not carry a directional adjective in the abstract or the conclusions. This is a
**restriction** my ruling would otherwise have lifted, and it is imposed here rather than
left for a reviewer to find.

**4b. The one test the ruling's numerical gate still bites — and it is the bound's most
defensible application (new in revision 8e, Q3).** Confining the numerical limit to
`kiba/random` leaves exactly **one flagged test in the whole grid**:
**`kiba/random M3_mlp` vs `C1b_rf_ecfp_aac`, ΔMSE −0.016268, p at the floor, Holm-rejected,
at 1.30 × the raw measured movement.** Dataset, regime, label scale and architecture family
all match the cell the movement was measured on, so **no transport argument is required and
none of § 10.3a item 1's objections applies**. That makes it the one place in the paper where
the bound speaks with full authority — and it says that a Holm-rejected claim is within
run-to-run noise. It must be reported as such: *"the MLP's advantage over the
information-matched Random Forest under the random split on KIBA is smaller than the
run-to-run variation we measured on this very cell, and we therefore do not read it as a
difference between the two learners."* **This is a claim the paper loses**, and it is the
only one the numerical gate removes.

> **Is this withdrawal affected by the reference cell's under-search? No — and the reason is
> narrower than one might hope (revision 8f, R2).** Item 4b uses **member 1, the untransported
> convention**, whose multiple is `effect ÷ movement`: **`r` does not enter it at all**, so
> the chain of § 10.3a item 6a cannot touch it in either direction. **But it does not follow
> that the withdrawal "stands more firmly".** What 4b *is* sensitive to is the **movement**
> itself, which was measured on the under-searched cell; whether a properly searched `M1`
> would move more or less between invocations is **unmeasured, and its direction unknown**. A
> smaller true movement would raise 1.30 × toward 3 × and could un-withdraw the claim. The
> honest statement is therefore: **the withdrawal is immune to the specific chain peer review
> identified, and remains exposed to an unmeasured quantity of unknown sign** — which is the
> same residual as § 10.3a item 6a's third form, and is disclosed, not resolved.

**5. Direction of this ruling, stated plainly because it is the self-serving one (N4).**
This ruling **restores directional adjectives to ~~12~~ 14 of Davis's 18 primary tests** that
the analyst's implementation had silenced (14 flagged → **0**, not → 2) *(corrected in
revision 8d, P2: "12" was `14 − 2` and presupposed the fractional form staying in the
flagging role, which N2 removes; with no numerical limit on Davis the implemented count is
**0 of 18** and the number restored is the full 14. **The correction makes my own ruling more
permissive than I stated it to be**)*, including claims the paper leans on
(`davis/colddrug M3_mlp` vs `C1b` +0.121329; `davis/coldtarget M1_deepdta` vs `C1b`
−0.111219). **It moves the paper in the direction of claiming more, and it was decided by
the agent whose earlier wording created the problem.** Three things keep that honest: the
withdrawn transport is refuted by arithmetic rather than by preference (item 1); the Davis
claims it restores are *not* released from constraint but moved onto Davis-measured ones
(item 4); and the choice itself is published (item 6). Readers who disagree with my
reasoning can apply the SD form themselves, because both multiples remain in `stats.csv`.

> **The second of those three is weaker than I wrote it, and audit 7 is right to say so
> (revision 8e, Q4).** Rescoped in item 4: on **two of the three Davis cells**
> (`coldtarget`, `random`) the "Davis-measured constraints" are a **disclosure, not a gate**
> — no setting's interval reaches its floor there — and the sign-consistency census
> (14 / 3 / 1, with every Holm-rejected test at 5/5) **removes no adjective at all**. So the
> net effect of revision 8c must be stated as the auditor states it, and is: **the
> withdrawal of the transport is correct and all four of its legs hold, but it moves 8
> Holm-rejected Davis tests off a numerical gate onto constraints that, outside
> `davis/colddrug`, are disclosure rather than restraint.** The compensating restrictions
> are the two named in items 4a and 4b — one Davis claim stripped of its adjective
> (`davis/coldtarget M3_mlp` vs `C2`) and one KIBA claim given up entirely
> (`kiba/random M3_mlp` vs `C1b`). **The paper must print that balance sheet, not only the
> withdrawal.**

**6. The choice must be visible — it is a researcher degree of freedom (N5), and its
counterfactuals must be reproducible (corrected in revision 8d, P1–P3).** The Methods
(not the supplement) must state: **which transport was chosen** (none — the numerical limit
is confined to the dataset and regime where it was measured); **that the alternatives were
available and what each would have done** (*"a multiple of the fold-to-fold SD would have
flagged 14 of 18 Davis primary tests and a fraction of the cell mean ~~2~~ **10** of 18;
neither is a measured relationship, and the SD form is invalid because the SD measures
split-identity variance, which the grouped bootstrap already prices in"*); and **that 19 of
36 tests were flagged under the implementation this ruling replaces** (14 Davis + 5 KIBA;
unaffected by the correction, because on Davis the fraction-flagged rows are a subset of the
SD-flagged ones). A reader must be able to see that the threshold was a choice, see what the
other choices would have cost, and re-derive either.

**The counterfactual family has FOUR members, not two, and "2 of 18" was never wrong
arithmetic — it was the untransported convention mislabelled (revision 8e, Q2).** Audit 7
found the origin of the figure I corrected in 8d, and **I recomputed all four counts myself
from `results/stats.csv` and `results/main_table.csv` before printing them here** (rule 3
clause 3: the auditor's figures were given to me to check, not to copy — all seven reproduce).
The reference cell is `kiba/random M1_deepdta` — **which is also the grid's one remaining
§ 10.1 D2 under-searched cell (8 distinct configurations of 12), so every `r`-based count in
this table is if anything too lenient; see item 6a** — with the values confirmed in P6 above:
**cell mean 0.17473584694208533, cell SD 0.0033824056387528143, movement
0.012516624862213832**.

| # | convention | transported unit | **Davis flagged (< 3 ×)** | KIBA |
|---|---|---|---|---|
| 1 | **untransported** — the raw movement applied as it stands | `0.0125166` | **2 of 18** | **5 of 18** |
| 2 | **fraction-of-mean** | `r × mean(cell means of the two comparators)`, `r = 0.0125166 / 0.1747358 = 0.0716317` | **10 of 18** | 8 of 18 |
| 3 | **SD-multiple, measured ratio** (what `analysis/s10` implements) | `3.700510 × mean(cell SDs of the two comparators)`, ratio `= 0.0125166 / 0.0033824` | **14 of 18** | 13 of 18 |
| 4 | **SD-multiple, the literal "≈ 4 ×"** used by § 10.3 item 1 and § 10.3a item 1's own reductio | `4 × mean(cell SDs)` | **15 of 18** | 13 of 18 |

All eight counts are **invariant** to whether the numerator is the exact movement or the
rounded 0.012517 (verified by recomputing both), which is the only reason the rounding in
earlier revisions did no damage.

**Ruling on which the Methods prints (B).** **All four**, in this table, with their
definitions — the spread *is* the argument of § 10.3a item 1, and reporting only one of them
would hide it. Where a single figure is unavoidable in prose, it is **member 3, 14 of 18**,
because that is what `s10` computed and what the superseded implementation actually applied;
**member 4's 15 of 18 must be printed beside it**, because § 10.3a item 1 performs its
refutation with the rounded 4 × and it would be indefensible to refute with one convention
and count with another without saying so. The one row that moves between members 3 and 4 is
**`davis/random M1_deepdta` vs `C1b`** (−0.118481), at **3.06 × at the measured ratio and
2.83 × at 4 ×** — 1.9 % above the threshold on one side of it and 5.7 % below on the other
(recomputed here). **A count that moves on the
second decimal of a rounding choice is exactly why the per-row multiples, not the totals,
are the publishable object** (item 6's boundary caution, now with a second instance).

**Member 1 is not a curiosity.** On **KIBA** the bound needs *no* transport at all — same
dataset, same label scale as the cell it was measured on — so member 1 **is** the correct
convention there, and the "19 of 36 under the superseded implementation" figure decomposes
as **14 Davis (member 3) + 5 KIBA (member 1)**. That reconciliation is now checkable rather
than asserted.

**The remaining elements of the definition are pinned as follows (P3, retained):** Any count
of this kind is meaningless without all five of the following, and the Methods must print
them beside the count:

| element | pinned value |
|---|---|
| numerator | the pooled primary effect `\|ΔMSE\|` from `results/stats.csv` — the same estimate the test reports, not a difference of cell means |
| **the ratio `r`** | `r = 0.012517 ÷ (published cell mean of kiba/random M1_deepdta) = 0.07163`. **The denominator is the five-fold *cell* mean, as § 9.6 and § 10.3 word it ("≈ 7 % of that cell's published mean"), not the fold-1 value 0.173195** — which is the whole of the 7.16 % vs 7.23 % difference. ~~⚠️ I back-solved the cell mean as **0.174754** from the analyst's printed 0.049627; `results-analyst` must **confirm it against `results/main_table.csv` and print it**, since every multiple in the paper is divided by it~~ **CONFIRMED AND CORRECTED 2026-12-17 (revision 8d, P6): the back-solve was wrong in the fifth decimal.** Read from `results/main_table.csv`, the cell mean is **0.17473584694208533** (= 0.174736, five folds, SD 0.0033824056387528143) and the movement is **0.012516624862213832**, so **`r` = 0.0716317**, not 0.0716264 — a difference of 5.29e-06. **Measured, not assumed: no multiple, flag verdict or counterfactual count moves** — the Davis fractional count is 10 of 18 under the artefact `r`, under the back-solved `r`, and under a rounded 0.012517 numerator alike, and the `s10` cache's cell mean was already bit-identical to `main_table.csv`'s, so no multiple ever printed was wrong. The exposure was to future re-derivation from this clause, not to anything on disk. The confirmed values and this correction are printed beside the table that uses them, per the requirement this clause imposed. ⚠️ **Revision 8f (R3): this denominator is the published mean of the grid's one remaining § 10.1 D2 under-searched cell (8 distinct configurations of 12), so `r` is if anything too small and the limit too lenient — the two facts may not be printed apart (§ 10.3a item 6a)** |
| denominator for a test | the **mean of the two comparators' cell means**. Setting-A's own cell mean is recorded as an alternative and gives the **same count** (verified by the analyst); a third convention — 7 % of setting A's own mean, which revision 8c's item 1 used — is **withdrawn** |
| threshold | multiple **< 3** |
| scope of the count | **tests, not cells**: all 18 Davis primary tests, **including the three whose comparator (`davis/colddrug C2_ligand_only`) publishes no mean** — they carry no claim under either rule, but they are inside the 18 and the count must say so |

**Boundary caution, from my own recomputation.** Reconstructing the Davis multiples from the
published effects and cell means reproduces the analyst's count (I obtain 6 flagged among
the `vs C1b` rows plus `davis/random M3_mlp` at 0.04 ×, consistent with 10 of 18 once the
`vs C2` rows are included) — **but one row sits on the boundary: `davis/coldtarget
M1_deepdta` vs `C1b` lands at ≈ 3.06 ×**, just outside the flag, and my `C1b` cell mean there
was obtained by subtraction rather than read. The count is therefore **boundary-sensitive by
one row**, and the Methods must print the per-row multiples rather than only the total, so a
reader can see which rows are near 3 × instead of trusting a headline count. *(Revision 8f:
`davis/coldtarget M1_deepdta` vs `C1b` is now confirmed at **3.06 ×** against cell means read
from `main_table.csv` rather than subtracted, and it turns out to be the row that moves under
**both** sensitivities in this section — the SD convention (8e, Q2) and the reference-cell
sensitivity below. One row, twice: it is the section's hinge and must be named wherever the
count is.)*

**6a. The reference cell is the grid's one under-searched cell — the chain is real, and this
is how large it is (new in revision 8f, R1–R3; raised in peer review, missed by seven
audits).**

The objection, stated at full strength because it is correct in structure: the movement is
measured on `kiba/random f1 M1_deepdta`; `r` is pinned as `movement ÷ that cell's published
mean`; **that cell is the only remaining § 10.1 D2 cell — 8 distinct configurations of 12,
which I verified here directly from `runs/hpo/kiba_random_M1_deepdta/study.db` (12 terminal
trials, 8 distinct parameter vectors) rather than from the disclosure**. Under-search inflates
the cell's mean ⇒ a larger denominator ⇒ a **smaller** `r` ⇒ a smaller transported unit ⇒
**larger** multiples ⇒ **fewer** tests flagged. **The reading limit is therefore weaker than
it should be, in the direction that favours our own claims, by our own disclosures** — and the
8-of-12 fact and the reference-cell fact were each printed while never appearing together.
That is the failure shape rule 3 clause 4 names: presence, not dependence.

**How large, measured rather than argued.** The adjacent architecture in the *same* cell,
`kiba/random M2_graphdta`, is **fully searched (12 distinct of 12, verified from its own
`study.db`)** and its published mean is **0.171277851** against `M1_deepdta`'s
**0.174735847** — a gap of **+0.003458**. Taking that gap as the indicative scale of an
under-search penalty on this cell (it is an indication, **not** a measurement: the two are
different architectures and a fully-searched `M1` need not land on `M2`'s mean):

| reference mean used | `r` | Davis fractional count | KIBA |
|---|---|---|---|
| **pinned: `M1` as published, 0.174735847** | **0.0716317** | **10 of 18** | 8 of 18 |
| `M1` corrected to `M2`'s level (−0.003458) | 0.0730780 | **11 of 18** | 8 of 18 |
| `M1` corrected by the `kiba/colddrug` precedent (−0.060482) — **transported here only to bound the arithmetic, and forbidden as an estimate** | 0.1095510 | 12 of 18 | 13 of 18 |

**So the answer to "how large" is: one row, under the plausible correction.** The flipped row
is `davis/coldtarget M1_deepdta` vs `C1b`, which sits at 3.06 × and **flips at `r` = 0.073073,
i.e. 1.02 × the pinned value** — the limit is within 2 % of changing that verdict and no
other. Every other Davis row needs `r` to move by ≥ 15 % (the next nearest flips at 1.15 ×)
or ≤ 81 % (the nearest below), so **no second verdict is in reach of any plausible
under-search correction.** The magnitude of the true penalty remains **unknown**; what is now
known is the *sensitivity*, and it is one row.

**A dilemma that limits the objection, from this document's own premises.** `r` is a
**ratio** of two quantities measured on the same cell. If run-to-run movement scales with the
MSE level — which is precisely the premise that would license a fractional transport at all
(§ 10.3a item 2) — then a change in the cell's level moves numerator and denominator together
and **`r` is invariant to the under-search**. If movement does *not* scale with level, the
fractional form was never a transport and **N2 already withdrew it from the flagging role**.
The chain therefore survives only in its third form: that search quality moves the *movement*
and the *mean* by **different** factors. Nobody has measured that, and it is now recorded as
the residual uncertainty rather than waved away.

**R2 — may `r` keep this denominator? Yes, and recomputing it on the clean cell would be
worse, by a factor of 2.7 and in the anti-conservative direction.** Of the three options put
to me, the second is the trap. Recomputing `r` against the fully-searched
`kiba/random M2_graphdta` also changes *which pair defines the bound*, and `M2`'s movements
are three to four times smaller than `M1`'s (0.003681 and 0.004535 against 0.007154 and
0.012516): `r` would fall from **0.0716317 to 0.0264774 — 0.370 × the pinned value — and the
Davis fractional count from 10 to 4, KIBA from 8 to 5.** Curing a one-row conservatism deficit
by **unflagging six Davis tests** is not a cure. **Ruling: `r` keeps the `M1 f1` pairing,
because among the four measured pairs it is the most conservative one available** — it uses
the largest movement and therefore the largest transported unit — **and the under-search of
its cell makes it slightly *less* conservative than it should be, not more.** The honest
summary is that we are using the strictest pair we measured and it is still probably one row
too lenient. Option three (declare the denominator uncertain) is adopted **in addition**, not
instead: see the disclosure below.

**R3 — the one-sentence disclosure, required wherever the reference cell or its movement is
named** (four places: § 9.6, § 10.3's pair table, this item, and the `r` row of item 6's
pinned-definition table — all four now carry it):

> *"The run-to-run movement that defines this limit was measured on `kiba/random`
> `M1_deepdta`, which is also the grid's one remaining under-searched tuning cell (8 distinct
> configurations of 12, § 10.1 D2); because under-search inflates that cell's mean and the
> limit is expressed as a fraction of it, the limit is if anything **too lenient**, and the
> one verdict within reach of a plausible correction is `davis/coldtarget M1_deepdta` vs
> `C1b_rf_ecfp_aac` (3.06 ×, flipping at 1.02 × the pinned ratio)."*

**Direction: this disclosure moves the paper toward claiming less** — it tells a reader that
our reading limit is probably weaker than it should be and names the row that would change.
It changes no published number and no flag verdict: the pinned `r` and the 10-of-18 count
stand, now with their sensitivity attached.

**6b. The objection that disclosure does not cure, stated as unanswered (new in revision 8f,
R4).** Peer review's judgement on revision 8c is that it is the one protocol change here that
**disclosure cannot repair**: a reading limit was loosened, *after* the 14 Davis rows it would
restore were visible, by the party whose claims it restored. **This document agrees, and says
so without softening:**

- **The three mitigations § 10.3a item 5 offers do not meet the objection.** That the
  withdrawal is refuted by arithmetic (item 1), that the restored claims move onto other
  constraints (item 4, itself rescoped in 8e to hold on one Davis cell of three), and that the
  choice is published (item 6) are all **reasons the argument is sound**. None of them
  distinguishes *"we found this argument because it is true"* from *"we found it because we
  needed it"*. No amount of further prose can, and adding more would make the apparatus worse
  rather than the finding safer.
- **Nor do the two self-imposed costs settle it.** Items 4a and 4b give up one Davis adjective
  and one Holm-rejected KIBA claim, which is evidence of good faith and **not** evidence of
  correctness: a motivated reasoner can also pay small costs. It is recorded as the former and
  must not be offered as the latter.
- **What would answer it is a measurement, not an argument: run-to-run repeat pairs on a
  Davis cell.** Two repeats of one Davis cold cell at a fixed configuration would convert the
  Davis limit from an extrapolation question into a measured one, and would settle N2
  empirically instead of by the mechanism argument. **No such run is proposed here** — the
  researcher has twice declined additional runs (`profile.md` § Researcher decisions, items 2
  and 3) and this ruling takes that as settled. The answer condition is recorded so that it is
  available if he ever reopens it, and so that a reviewer can see we know what would settle it.
- **Therefore the Methods must state the objection itself**, in roughly these terms: *"the
  decision to withdraw the numerical limit on Davis was taken after the affected rows were
  visible, by the authors whose claims it affects; we report the argument, the counterfactual
  counts under all four conventions, and the two claims we withdrew, and we note that no
  disclosure can establish that the argument was not motivated — only a Davis repeat
  measurement, which we did not perform, could."* **Peer review also judged the non-transport
  arguments (N1's `4 × 0.153676 = 0.614704` reductio and N2's best-epoch mechanism argument) to
  be arguments from measurement and to survive hostile reading; that is recorded here as the
  reason the ruling stands despite the objection, not as a reply to it.**

---

## 11. Reference numbers from the literature (random split, Davis / KIBA)

### 11.0 Locally measured floors and ceilings — **measured here, not quoted** (new in revision 2)

These are the only numbers in § 11 that are **ours**. They were produced by a local run over `experiment/data/processed/*_pairs.parquet` on 2026-12-07 and must be regenerated by `src/noise_ceiling.py` → `results/noise_ceiling.json` before they appear in the manuscript (system rule 2). They are **not** literature values and must never be presented as such.

| Reference level | Davis (all pairs) | Davis (non-censored, `pKd > 5`) | KIBA |
|---|---|---|---|
| **Constant predictor** `ŷ = mean(y)` → MSE = Var(y) | **0.8005** | **1.0963** | **0.7005** |
| **Irreducible label-noise floor** `MSE_floor` (§ 2.5) | **0.03223** | **0.07124** *(revision 3: corrected from 0.08413, which was `MSE_floor^(full-opt)` — see § 2.5.2)* | **0.00092** |
| n pairs used | 30,056 | 9,125 | 118,254 |

Two reporting rules follow, and they are not optional:

1. **Every MSE printed in this paper is printed next to the constant-predictor MSE of the same evaluation set.** Davis labels sit 69.64 % at `pKd = 5`, so an MSE column without its floor is unreadable: a model that predicts the mode alone reaches 0.8005, and under cold-start a model that *collapses to the mode* can look respectable. In the tables this is a dedicated column; in Figure 1 it is a horizontal reference line. The same rule applies to the A5 block, where the floor is recomputed on `E(k)` (it differs from the dataset-level value, because `E(k)` is a subset).
2. **The noise floor is printed in the same place**, so the reader sees how much of the reported MSE is reducible at all. On Davis the floor is 4.03 % of the constant-predictor MSE and ≈ 19 % of the best published Davis MSE in § 11.1 — a Davis-specific result (§ 2.5.3); on KIBA it is negligible and must be reported as such rather than inflated into a general claim.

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

**GraphDTA, Davis** — ⚠️ **CORRECTED IN REVISION 8G (S8): the GraphDTA row below is HiF-DTA's own five-fold *re-run* of GraphDTA, not GraphDTA's published figure. The original, read from Nguyen et al. 2021 Table 2 (GIN) by `citation-verifier`, is CI 0.893 / MSE 0.229** — and **0.229 is the value § 11.5 uses and the paper must print**; `~~0.232~~` is retained below only as the third-party restatement it always was. This is a **travelling number of exactly the family tracked since revision 8b, and it had reached a mandatory table**: it entered as "GraphDTA on Davis", was labelled "third-party reported" in its own caption, and would have been read as the publishers' figure by anyone who did not re-read that caption. § 11.3 item 2 existed to catch precisely this, and it did — on discharge rather than on entry.

Source of the table below: HiF-DTA (arXiv:2510.27281), Table 3, retrieved via Lacuna `get_paper(art_2b7c1384378a4e71bbec6ca1a8893f7a, view="fulltext")`. **Third-party re-run, 5-fold CV protocol — not the publishers' own numbers.**

| Method | CI ↑ | r_m² ↑ | PCC ↑ | MSE ↓ |
|---|---|---|---|---|
| **GraphDTA** *(HiF-DTA's re-run; the original is 0.893 / 0.229)* | ~~0.888~~ | **0.699** | **0.8475** | ~~0.232~~ |
| AttentionDTA | 0.8947 | 0.7404 | 0.8721 | 0.1912 |
| ColdDTA | 0.8938 | 0.7606 | 0.8861 | 0.1695 |
| PSICHIC | 0.884 | 0.7262 | 0.8802 | 0.1783 |
| HiF-DTA | 0.9026 | 0.762 | 0.8921 | 0.1654 |

**KIBA, same source, Table 5** (for context on the current frontier): AttentionDTA CI 0.8799 / MSE 0.1668; ColdDTA CI 0.8689 / MSE 0.1762; AttentionMGT-DTA CI 0.893 / MSE 0.14; PSICHIC CI 0.8816 / MSE 0.1556; HiF-DTA CI 0.8948 / MSE 0.1387. **The table contains no GraphDTA row for KIBA.**

**From `literature.md` § 4a (abstract-level, re-verify before citing a number):** Bidgoli, Mahdavi & Malek 2026 (`10.1186/s13321-025-01146-6`) — Davis MSE 0.182 / CI 0.915; KIBA MSE 0.135 / CI 0.902. The strongest random-split DTA figures in the survey.

### 11.2 `not retrieved` — must be read from the source tables, must never be guessed

| Quantity | Status |
|---|---|
| **GraphDTA on KIBA** (MSE, CI) | ~~**not retrieved**~~ ✅ **RETRIEVED, revision 8g: MSE 0.147 (Nguyen et al. 2021 Table 3, GIN), read by `citation-verifier` from the original table. Our R6 figure is 0.279019 — see § 11.5, where this becomes the paper's calibration failure.** The row is kept to record that it was the last `not retrieved` cell and that it mattered |
| **DeepDTA / GraphDTA under cold-drug or cold-target on Davis/KIBA** (MSE, CI) | **not retrieved.** ⚠️ **ATTRIBUTION CORRECTED IN REVISION 8G (S9):** #16 (Nguyen et al. 2022, `10.1093/bib/bbac269`) was credited here — and in `literature.md` #16 — with **KIBA** and a **cold-pair** regime it does not have. Verified from the full text: its datasets are **Davis and PDBbind v2019**, and its regimes are **cold-drug and cold-target only**. The error is inherited from `literature.md` and must be fixed there too; nothing in this design depended on it, because the cell was `not retrieved` either way. #16 still defines and reports these regimes, but no numbers appeared in retrieved text. #39 reports Davis cold-drug/cold-target as **median AUC** on a *cleaned* 25,772-pair Davis with LOO folds, which is neither our metric nor our split |
| **RF-ECFP4, ligand-only, target-only on standard Davis/KIBA affinity regression** | **not retrieved.** Atas Guvenilir & Doğan (2023) report `only-ecfp4` Spearman 0.302 / 0.379 / 0.709 (fully-dissimilar / dissimilar-compound / random) and `random200` 0.193 / 0.436 / 0.861 — but on **ChEMBL protein-family datasets and mDavis**, not standard Davis/KIBA (verified in full text, `contested-refs.md` § ب.2). Their numbers are a qualitative expectation, **not** a baseline for our table |
| MolTrans, DrugBAN, TransformerCPI, HyperAttentionDTI, DataDTA on Davis/KIBA | **not retrieved** (`literature.md` § 4a already flags this). Out of scope here anyway |

### 11.3 How these numbers may and may not be used

1. They are **context, not a leaderboard we enter.** Every number above comes from a *different* split (DeepDTA's own 6-fold protocol, or HiF-DTA's 5-fold CV), different tuning and different implementations. Our random-split numbers will not be directly comparable.
2. Three of the five Davis/KIBA rows are **third-party restatements** ("reported from Öztürk et al. 2018"). Before submission, `citation-verifier` must read **Öztürk et al. 2018 Table 2/3 and Nguyen et al. 2021 Table 2 directly** and either confirm or correct every value used. `profile.md` already carries this caveat: *"Baseline numbers for GraphDTA … were not available in retrieved abstracts; any number used must be read from the papers' own tables."*
3. Only the **R6 calibration run** (§ 10, § 10.2) produces a figure that is legitimately comparable to these, because it uses the publishers' own split files. **Revision 8 sharpens what "comparable" covers:** R6 shares the publishers' **split files and untuned hyperparameter centres**, *not* their training schedule (ours: 150 epochs, early stopping disabled as of § 10.2, best-validation checkpoint, one of the five published training folds spent on validation). The paper must say exactly that; "comparable" here means *the same evaluation pairs*, not *the same experiment*.

### 11.5 The calibration outcome — DeepDTA lands in the published regime, GraphDTA does not, and what the paper may therefore claim (new in revision 8g, S1–S6)

**§ 11.3 item 2 is discharged.** `citation-verifier` read the four reference values from the publishers' own tables. This section rules on the consequence, which is the most consequential ruling in this document: **one of the three models under test did not survive its own calibration check.**

**The comparison, with the gaps expressed in the one unit this study has measured** (run-to-run movement 0.0125166, § 10.3; all four gaps recomputed here from `results/r6_calibration.json` against the verifier's readings, which are treated as *his* readings from the original tables and not as established here):

| model / dataset | ours (R6, fixed budget) | published | gap | **as a multiple of our measured run-to-run movement** | as % of published |
|---|---|---|---|---|---|
| **DeepDTA / Davis** | 0.255850 | 0.261 *(Öztürk 2018 Table 3, CNN/CNN)* | **−0.005150** | **0.41 ×** | −2.0 % |
| **DeepDTA / KIBA** | 0.195813 | 0.194 *(Öztürk 2018 Table 4)* | **+0.001813** | **0.14 ×** | +0.9 % |
| **GraphDTA / Davis** | 0.307697 | 0.229 *(Nguyen 2021 Table 2, GIN)* | **+0.078697** | **6.29 ×** | **+34.4 %** |
| **GraphDTA / KIBA** | 0.279019 | 0.147 *(Nguyen 2021 Table 3, GIN)* | **+0.132019** | **10.55 ×** | **+89.8 %** |

**S1 — the finding, in the only words the measurement supports.** Both DeepDTA gaps are **inside** the run-to-run movement this study measured on its own hardware; both GraphDTA gaps are **6 to 11 times** it. So: *our DeepDTA re-implementation is indistinguishable from the published one at the resolution we can measure; our GraphDTA re-implementation is not, on either benchmark.* "Lands in the published regime" is the strongest available phrasing for DeepDTA and **"matches" or "reproduces" are forbidden** — a gap inside the noise is an absence of evidence of difference, not evidence of agreement.

**S2 — is the GraphDTA gap a re-implementation failure or a protocol artefact? The protocol cannot carry it, and here is the argument from the artefacts.** The real protocol difference is that our R6 spends published training fold 5 on validation (§ 10.2 item 1), so we train on **four fifths** of the published training data while Nguyen et al. train on all five. That is a genuine ~20 % data deficit and it is a genuine partial explanation. But:

- **The handicap is common to both of our R6 runs, and the failure is not.** The same fold-5 carve-out applies to DeepDTA, which lands within 0.41 × and 0.14 × of its published values — on Davis it is *numerically better* than published. **A handicap present in both arms cannot explain a divergence that appears in only one of them.** The burden therefore shifts to our GraphDTA implementation or its untuned published-centre configuration.
- **The easy excuse available for DeepDTA is not available here.** DeepDTA's published figure is the mean of five models with hyperparameters tuned by 5-fold CV on the remainder; GraphDTA's is a **single untuned run with parameters chosen a priori, no SD** — i.e. run the same way as ours. The one architecture whose published protocol most resembles ours is the one we fail to approach.
- **What cannot be attributed, stated as unmeasured.** We have **no run of our GraphDTA on the full published training set**, so the share of the 34.4 % / 89.8 % attributable to the data deficit is **unknown**, and graph encoders may well be more data-hungry than the CNN. The deficit is not ruled out as a *contributor*. **It is ruled out as a sufficient explanation, and it may not be used to retain any claim the calibration does not support** — which is the precise failure mode this ruling exists to prevent.
- **The internal cross-check I offered as reassurance in § 10.2 item 8(e) must be withdrawn: once the comparator existed, it pointed the other way.** Our own tuned, full-data `kiba/random M2_graphdta` cell reaches **0.171278 ± 0.003916** against a published KIBA GraphDTA of 0.147 (**+16.5 %**), and `davis/random` **0.250850 ± 0.011772** against 0.229 (**+9.5 %**) — both worse, on splits that are *not* comparable (§ 11.3 item 1) but that were offered precisely as evidence the implementation "is not structurally weak". **They are not that evidence.** Struck in § 10.2 item 8(e).

**S3 — the demotion, and exactly what it covers.** `M2_graphdta` is demoted from *a model under test* to **a re-implementation with a documented calibration divergence**. Its numbers are reported in full; **no claim about GraphDTA-the-published-architecture may rest on them.** Scope, enumerated so it cannot drift:

| affected | status |
|---|---|
| the **12 primary tests** with `setting_a = M2_graphdta` (#2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 — **7 of them Holm-rejected**) | estimates, intervals and adjusted p-values still printed; **relabelled "not calibration-supported"**; may not carry a directional claim about GraphDTA in the abstract or conclusions |
| the **4 pooled A5 rows** with `M2_graphdta` (davis C1, davis C2, kiba C1, kiba C2) | reported with the caveat. **This removes a finding that cut against us** — § 8.4's "δ dominates for GraphDTA specifically" in `davis/C1` and `kiba/C2` (`results-analysis` § 10 item 6) — and that must be said, not quietly dropped |
| **RQ5 τ and Friedman/Nemenyi**, which rank all 7 settings including `M2` | computed values stand; the **M2-excluded variant is reported as a sensitivity only**, by the same machinery § 10.1 consequence 3 already requires for the D2 cells |
| the `davis/coldtarget` and `kiba/coldtarget` GraphDTA readings | caveated; little rests on them — only #17 is Holm-rejected among the four cold-target GraphDTA tests |

**S4 — what may NOT be done, and it is the tempting move.** **The pre-registered family stays at 36 and the multiplicity corrections stay exactly as computed.** Removing GraphDTA's 12 tests would shrink Holm's within-cell `m` from 6 to 4 and BH's family from 36 to 24, which would make **every surviving p-value more significant** — i.e. it would convert our own calibration failure into statistical strength. That is forbidden outright: the family was fixed before the grid ran (§ 7.3, revision 5) and a calibration result is not a licence to re-open it. GraphDTA's tests therefore **continue to consume α** while being uninterpretable as claims about GraphDTA. This is the conservative direction and the only defensible one.

**S5 — does the central cold-drug reversal survive? YES, and GraphDTA was never load-bearing for it.** Recomputed from `results/stats.csv`:

| cell | the reversal's surviving support (GraphDTA excluded) |
|---|---|
| `davis/colddrug` | **#7** `M1_deepdta` vs `C1b` **+0.081063** [+0.030569, +0.133363], p_adj = 0.011, **Holm-rejected**; **#9** `M3_mlp` vs `C1b` **+0.121329** [+0.049423, +0.186238], p_adj = 0.0072, **Holm-rejected** |
| `kiba/colddrug` | **#25** `M1_deepdta` vs `C1b` **+0.121790** [+0.107894, +0.136674], **Holm-rejected**; **#27** `M3_mlp` vs `C1b` **+0.066592** [+0.056506, +0.077706], **Holm-rejected** |

**Four Holm-rejected tests on two independent benchmarks, two architectures, neither of them GraphDTA.** And on Davis, GraphDTA's own cold-drug test (**#8**, +0.114273, p_adj = 0.0648) **was never Holm-rejected in the first place** — so GraphDTA contributed exactly **one** Holm-rejected row (#26) to the reversal, and the claim does not depend on it. **19 of the 26 Holm-rejected primary tests survive the demotion.** The paper's one established claim is intact, and it should be restated over `M1_deepdta` and `M3_mlp` explicitly, as the reviewer suggests.

**S6 — a correction to the brief that commissioned this ruling, recorded because it is the ninth instance of the travelling-number family.** The affected cold-drug tests were given to me as "**26 and 28**", with "25 and 27 survive". Reconstructing § 7.3.1's generating rule (dataset × regime × control × model) — a reconstruction that reproduces `results-analysis`'s independently published "#25 = M1 vs C1b" and "#28 = M1 vs C2" exactly — **#28 is `M1_deepdta` vs `C2_ligand_only`, not a GraphDTA test at all.** The GraphDTA cold-drug tests are **#8 and #11 (Davis)** and **#26 and #29 (KIBA)**. The brief's set was wrong in one of its two members and omitted the Davis pair. "25 and 27 survive" is correct. **Nothing downstream was affected because the numbering was recomputed here rather than copied** (rule 3 clause 3), which is the first time that clause has caught an error on its way in rather than after the fact.

**Direction of every ruling in this section: down.** The paper loses 7 Holm-rejected tests from its interpretable claim set, loses one of three models as a model, loses the GraphDTA A5 finding, loses § 10.2 item 8(e)'s reassurance, and gains a prohibition on reading its own DeepDTA figures favourably (§ 11.6). It gains nothing. What it keeps is the claim it was written to make.

### 11.6 Table 7 (R6 against the literature) — caption rule (new in revision 8g, S7)

**Table 7 may be printed, and must carry this prohibition.** Both DeepDTA gaps (0.41 × and 0.14 × the measured movement) are **inside** the only noise this study has quantified, so:

> **No DeepDTA difference in this table may be read as a difference — in either direction.** In particular our Davis figure (0.255850) being numerically *lower* than the published 0.261 is **not** evidence that our re-implementation is better, equal, or worse: it is a gap of 0.41 × the run-to-run movement we measured on our own hardware (§ 10.3), i.e. unresolvable. The admissible reading is exactly one sentence: *"our DeepDTA re-implementation lands within the run-to-run variation we measured of the published values on both benchmarks; our GraphDTA re-implementation is 6.3 × (Davis) and 10.6 × (KIBA) that variation away from its published values."*

**The caption must also carry the three protocol differences** (DeepDTA's published figure is a five-model mean tuned by 5-fold CV; GraphDTA's is a single untuned a-priori run; ours is a single untuned run at the published centres **with one of the five published training folds spent on validation**) and state that the comparison is fair **in the evaluation pairs only** — the verifier's own judgement, adopted here verbatim.

### 11.4 Transparency: what Lacuna's benchmark endpoint does and does not supply

*(Section order note: § 11.5 and § 11.6 were inserted above this heading in revision 8g, so the headings read 11.3 → 11.5 → 11.6 → 11.4. The numbers are left as they are because the revision-8g changelog and § 0 reference them; nothing is missing.)*

**As first written (2026-12-05), and now superseded in its factual claim.** ~~`search_benchmarks(query="Davis KIBA drug target affinity")` returned **0 results**; `search_benchmarks(query="Davis")` returned 28 benchmarks, **all of which are the video-object-segmentation DAVIS family** (DAVIS 2016/2017, Ref-DAVIS17, TAP-Vid-DAVIS, …). Lacuna's curated benchmark graph contains **no Davis/KIBA drug–target-affinity cohort**, so `get_benchmark_results` could not be used and no evidence-backed cohort of Davis/KIBA DTA scores exists there.~~

**Corrected and re-verified 2026-12-14 (revision 8, J6 — measured by `experiment-designer` with the connector, not taken from another agent's report).** Keyword search still fails (`search_benchmarks(query="KIBA drug target affinity")` and `(query="Davis kinase binding affinity")` both return `total: 0`), but **resolving the slugs directly does return DTA evidence**:

| slug | what it resolves to | DTA observations | protocols returned |
|---|---|---|---|
| `kiba` (`bmk_a703e086429afbff`) | a **DTA benchmark**, `default_task = drug-target-interaction-prediction`, `is_curated: false`, 18 papers, **39 observations** | 8 tagged `drug-target-affinity-prediction`, 22 `drug-target-interaction-prediction`, 4 `drug-target-binding-affinity-prediction` | "authors' proportional dataset split; results are not from 5-fold cross-validation"; "five-fold cross-validation"; "cold-both … mean across 10 folds"; random / drug-based / protein-based / new-drug-protein splits |
| `davis` (`bmk_f6c4a063b25b02f7`) | the **video-object-segmentation** node (`default_task = video-object-segmentation`, 764 observations, 280 papers, `is_curated: false`), which nevertheless **carries 21 observations tagged `drug-target-affinity-prediction`** plus 6 `drug-target-interaction-prediction` | 21 + 6 | regimes `cold-both`, `five-fold-cross-validation`, `0-shot`; splits `val`, `test`, **`cold-drug`**; only one DTA cohort is formed (`drug-target-affinity-prediction:rmse:raw:unspecified:standard`) |

**The consequence is unchanged, and now rests on protocol mismatch rather than on absence: no number from this endpoint may be printed as a comparison row in this paper.** Three reasons, each sufficient: (1) **not one** returned point uses the Öztürk/Nguyen **published-split** protocol that § 11.3 item 3 makes the sole basis of comparability — the protocols on offer are proportional splits, five-fold CV and cold-both-over-10-folds; (2) both nodes are `is_curated: false` with no scientist-approved reproducible baseline (`kiba`: *"Stage 1 rejected … introducing_paper_unknown"*; `davis`: *"weak_or_stale_strawman"*), and the `davis` node mixes a DTA minority into a video-segmentation benchmark, so its cohort statistics are not a DTA leaderboard; (3) cross-split comparison of MSE between Davis and KIBA protocols is already forbidden by § 11.3 item 1 and § 7.2.1.

**What it *is* now good for, and this is a gain:** the endpoint returns **verbatim source quotes with line numbers and file SHA-256s** for each observation, so `citation-verifier` may use it as a *retrieval aid* when discharging § 11.3 item 2 — while the authority for every printed number remains the original table in the original paper. `get_paper("10.1093/bioinformatics/bty593")` returning `found: false` (the DeepDTA paper is outside the indexed corpus) is **unchanged**, which is why § 11.2's `not retrieved` rows and § 11.3 item 2 both stand in full. Every reference number in § 11.1 was and remains obtained by reading **full text of indexed ML/AI papers that tabulate those baselines** (`get_paper(view="fulltext")`), which is why they are third-party restatements.

**One lead recorded, not used:** the `kiba`/`davis` cohorts include cold-split DTA work (e.g. `cold-both` and `cold-drug` tagged observations, and a paper on mitigating cold-start in DTA by interaction-knowledge transfer) that `literature-scout` should screen for the cold-start framing of § 0 — as literature, never as a number in our tables.

---

## 12. Implementation plan — ordered hand-offs

| # | Owner | Deliverable | Gate before proceeding |
|---|---|---|---|
| **0** | **operator (mandatory before every long batch — new in revision 7)** | **Phase 0, the launch rehearsal.** Four commands, in this order, none of which trains anything: `git status --porcelain` (must print **nothing**) · `python tests\run_checks.py` (all tests) · `python src\run_all.py --progress` (the true state on disk, not an assumption) · `python src\run_all.py --blocks <blocks> --dry-run` (must print a **plan**, not an `ABORT`) | all four clean. **Why this step exists:** four audit rounds inspected the **code** and none inspected the **run procedure**, so the first real launch died after 45 seconds on a purely procedural defect — a block wrote a Git-tracked file, the tree went dirty, and the § 9.6 commit gate (which `train.run_one` checks **per run**) then blocked everything after it, mid-batch |
| 1 | `dataset-curator` | Davis + KIBA in `D:\ResearchSystem\datasets\davis-kiba\`; `experiment/data/selection.md`; `experiment/data/data-card.md` with SHA-256s, license, and written answers to V1–V5 (§ 2.4) | V1 and V2 pass, or the deviation is documented and accepted |
| 2 | `ml-engineer` | `src/splits.py` → the 10 manifests of § 4.4 + `*.audit.json`; `MANIFEST.sha256` | all § 4.1 assertions pass; KIBA achieved pair fractions within ±2 pp |
| 3 | `ml-engineer` | `src/leakage_descriptive.py` → § 5.3 Tanimoto and sequence-identity distributions; 3 figure panels; `results/leakage_descriptive.csv` | sanity: random-split NN-similarity must be visibly **higher** than cold-split; if not, step 2 has a bug |
| 4 | `ml-engineer` | `src/features.py` (ECFP4, AAC, char encoders, graph cache), `src/metrics.py` (§ 1 incl. the O(n²) CI validator), `src/runner.py` (run dir, env capture, git gate) | `metrics.py` unit-tested against hand-computed CI/Pearson/Spearman on a 10-point toy set |
| 5 | `ml-engineer` | **Cheap settings first:** M3, C1, C2, C3 across all cells (60 GPU runs + 30 CPU runs, ≈ 3.5 GPU h) | end-to-end pipeline validated on cheap runs before any expensive run |
| 5b | `ml-engineer` | **§ 9.0.3 timing gate (new, revision 4):** 3 epochs of every `(dataset × neural setting)` → `results/time_calibration.json`; plus one complete HPO cell under § 6.4 (KIBA cold-target M2) recording trials pruned and epochs consumed | ≈ 15 min. **§ 9.2's totals are rewritten from this file before the researcher is asked to approve any hour figure** (§ 13 item 14) |
| 6 | `ml-engineer` | HPO, all 72 cells, `B = 12` (§ 6) → `runs/hpo/*/study.db` + `results/hpo_selected.json`. **Revision 4: under the § 6.4 rules** (`epoch_fraction 1.0`, `patience 15`, `min_epochs 30`, ASHA `min_resource 30` / `reduction_factor 3`, `kiba_train_subsample 1.0`) | 12 completed trials per cell; no cell silently short; per-cell `trials_pruned` and `epochs_consumed` logged for the § 6.4 equal-allowance table; **blocked on § 13 item 14** |
| 7 | `ml-engineer` | Main grid, **Davis** (M1, M2 added): 30 GPU runs, ≈ 2.5 h | per-fold metrics written; no manifest-hash mismatch |
| 8 | `ml-engineer` | Main grid, **KIBA** (M1, M2): 30 GPU runs, ≈ 8.3 h | R1 watch: RAM headroom logged each run |
| 8b | `ml-engineer` | **`src/noise_ceiling.py`** (§ 2.5) → `results/noise_ceiling.json`: `MSE_floor` and `CI_ceiling` per dataset and per (regime × fold) test set, plus the dataset-level table of § 2.5.3 | the regenerated Davis/KIBA values reproduce § 2.5.3 (0.03223 / 0.00092) to 5 decimals; no GPU |
| 9a | `ml-engineer` | **`src/a5_control.py`** (§ 8.5) + `configs/a5.json` → the four `*_a5-C*_k3.json` manifests + audits; `--dry-run` reproduces the feasibility table of § 8.2.4; `SUPERSEDED_BY` stamped into the four old `*_ctrl-C*` files; `MANIFEST.sha256` regenerated | **every flag in § 8.5.3 `matching` is `true`** for all 12 fold-cells, with the one declared exception (Davis `deficit_frac` where `cold_arm_source = "train"`). No matching parameter hard-coded |
| 9b | `ml-engineer` | **A5 runs** (§ 8.2.5): 48 WARM GPU/CPU runs + **24** Davis matched-COLD runs ≈ **5.8 GPU h**; COLD-on-KIBA and FULL arms extracted from saved `predictions.parquet` | `identity_residual < 1e-9` on every (cell, fold, setting) row of `results/a5_decomposition.csv`; `ν` and `δ` reported with their bootstrap CIs; `ν_share` suppressed where `T_E` is not bounded away from 0 |
| 10 | `ml-engineer` | **R6 calibration replication** on the published 6-fold split. ⚠️ **Re-specified in revision 8 (§ 10.2 item 4): fixed `max_epochs = 150` with early stopping disabled for the `r6` block only, publishers' untuned centres kept, `--use-hpo` forbidden for any published figure, all four runs re-run (≈ 1.3 GPU h), the existing four runs retained on disk.** Optional and recommended (§ 10.2 item 7, **researcher's approval required**): 5 validation-fold rotations per cell instead of 1 → 20 runs, ≈ 6.7 GPU h, reported as mean ± SD | result printed next to § 11.1 **with `best_epoch` and `epochs_run` in the same table**, both the patience-stopped and the fixed-budget figures shown **under the § 10.2 item 9 caption (provenance, not an ablation)**, and the § 10.2 item 8 statements attached. **Executed 2026-12-15; outcome in § 10.2 item 6** |
| 11 | `ml-engineer` | `src/aggregate.py` → `results/all_runs.parquet`, `main_table.csv`; `src/stats.py` → grouped bootstrap, Holm/BH, effect sizes, Friedman/Nemenyi, RQ5 τ table; A6/A7 re-analyses from saved predictions | every manuscript cell traceable to a run-id |
| 12 | `experiment-auditor` | audit report: leakage, split integrity, metric correctness, budget parity, statistics. **Plus, added in revision 8b (L7): a standing cross-clause pass over this document** — every clause the current revision presupposes, read against it, and **every negative claim about the artefacts checked against an enumeration of the artefacts** (not against the cases the author happened to cite). Five such disagreements have been found so far, each by running something rather than by reading | **no results chapter is written before this clears** (system rule 3). The cross-clause pass is part of clearing it |
| 13 | `results-analyst` → `academic-writer` | tables + the 3 locked figures (performance collapse; convergence curves; similarity distributions) and the Results/Discussion text | — |

**Three operating rules, binding (1–2 from the failed first launch, revision 7; 3 added in revision 8a):**

1. **A block that writes a Git-tracked artefact is never combined in one command with a training block.** Manifest/calibration/aggregation blocks dirty the tree the moment they succeed, and the § 9.6 gate is evaluated per run, so a mixed command fails *after* consuming GPU time rather than before. The runner now refuses such a combination outright and prints the two correct commands to issue instead.
2. **The runner does not commit, by design.** An automatic commit would manufacture a code revision that no human reviewed, and §  9.6's audit trail depends on the commit hash denoting reviewed code. The operator commits between blocks; that is the intended friction, not an omission.

3. **Cross-clause read-back before any revision of this document is called final (added in revision 8a, binding on `experiment-designer`).** Three defects of one class have now been found — § 8.4.1 criterion 1 vs § 8.2.3's deliberate WARM mismatch (A3-C3); § 8.4.2 condition 2 vs G5's vocabulary (J2/J4); § 10.2's dominance argument vs § 9.6's non-determinism disclaimer (K1) — and in every case **both clauses were already in this document, written in different revisions, and never read against each other.** None was caught by re-reading the clause being written; each was caught by *running* something. Therefore: whenever a revision adds or rewrites a clause, its author must name the clauses elsewhere in this document that the new one **presupposes** — a distribution, a determinism property, a vocabulary term, a granularity, a budget — and read each of them, citing the section numbers in the changelog entry. **A revision whose changelog cites no cross-clause read-back has not had one.**

   > **Amended in revision 8b, after the rule failed on its first outing.** I wrote this rule on 2026-12-15 and the very next audit found **two more** instances (the fourth: J4 vs § 8.4.2's "ν and δ remain meaningful", ruled in L6; the fifth: § 9.6/§ 10.2 item 10's "no two runs share a configuration" vs four repeat runs sitting on disk, struck in L1). So the rule as written is necessary and **not sufficient**, and two things are added:
   > 1. **The read-back is performed by a different agent than the author.** Four of the five instances were invisible to me *while I was writing the clause that contradicted the other one*, because the presupposition was mine and I could not see it by re-reading my own text. `experiment-auditor` now owns a standing cross-clause pass, and it is listed as such in § 12 step 12.
   > 2. **A clause that asserts a negative about the artefacts must name the enumeration that establishes it.** "No two runs share a configuration", "no paper reports this control", "the endpoint contains no cohort" — each of the three turned out to be a universal inferred from the handful of cases I had checked (L1, § 11.4/J6). Such a clause must cite the command or the script that enumerated the whole set, or be written as "I did not find", not "there is none".
   > 3. **(revision 8d) A figure this document makes mandatory in the paper must be recomputed by its author from the artefacts, whoever supplied it.** "2 of 18" (§ 10.3a item 6, corrected to 10) was not measured by me: it arrived in a brief, I promoted it into a mandatory Methods figure, and one division would have refuted it. Any count over tests or cells must also be published with its full definition — numerator, denominator, threshold, and whether it counts tests or cells. A count without those four is not checkable, and an uncheckable mandatory figure is worse than a larger one: it invites a reader who refutes it to recheck everything else. **Inherited numbers are not read-back; they are the thing read-back is for.**
   > 4. **(revision 8e, Q1) A correction is not complete until the clauses that *state* the corrected figure are enumerated — and the changelog row being corrected is the nearest clause of all, not an exempt one.** Revision 8d struck two figures in § 10.3a and recorded that it had "checked clause by clause: § 10.3a items 2, 3 and 4"; the wrong figures survived in changelog rows **N4** and **N5** and in **`design.md:10`** — the three places a writer is most likely to copy from, and the exact path by which the wrong figure entered this document. **A correction must therefore search the whole document for the struck value**, not reason about which clauses "depend on" it: dependence was the wrong test, because N4 and N5 do not *depend* on the figure, they **are** it.
   >
   > **The deeper cause, named so a reader of this document knows what to distrust:** this design states most rules twice — once as a normative clause and once as a worked example or a measurement — and **the examples age faster than the clauses**. Every one of the five disagreements was between a current rule and a stale companion. When in doubt, the normative clause and the latest revision govern.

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

9. **تنبيه نزاهة قديم (لا قرار، لكن يجب أن تعرفه):** ثلاثة من أرقام DeepDTA/GraphDTA المرجعية في § 11.1 **منقولة عن أوراق أخرى** تُعيد سردها ("reported from Öztürk et al. 2018")، و**GraphDTA على KIBA غير مُستخرج إطلاقاً**. قبل التقديم يجب أن يقرأ `citation-verifier` جداول Öztürk et al. 2018 و Nguyen et al. **2021** (صُحّحت السنة في التنقيح 2) **مباشرة**. ولا يُكتب أي رقم من الذاكرة.

### البنود الجديدة في التنقيح 2 (2026-12-07)

> البنود 11–13 **قرارات اتخذها المصمّم** ولا تحتاج موافقتك (مُثبَّتة في المتن). البند **10 وحده** يحتاج قرارك لأنه يمسّ الميزانية التي اعتمدتها.

10. **تجاوز ميزانية بـ 1.1 ساعة GPU (24.7 ← 25.8 ساعة، +4.5 %) — يحتاج موافقتك.** *(حُدِّث في التنقيح 3: كان التقدير +0.73 ساعة بناءً على حساب سعة خاطئ عندي، كشفه `ml-engineer` بالتشغيل — راجع سجل التغييرات D1.)*
   **الموصى به: اعتمد 25.8 ساعة.**
   السبب: إصلاح § 8.2 يحتاج ذراعاً «cold مُطابَقة الحجم» على **Davis فقط**، و**على النظامين الباردين لا على cold-drug وحده**: 6 خلايا × 11 دقيقة = **66 دقيقة GPU** (18 تشغيل GPU + 6 CPU). بغيرها لا يمكن مطابقة عدد أزواج التدريب وعدد الكيانات المتمايزة في وقت واحد على Davis. وهذا **مُبرهَن** لا مُقدَّر: `السعة ≤ N_parent − g·|U_te| + (أزواج U_te − |E|)` حيث `g` درجة المعرّف الواحد (442 للأدوية، 68 للأهداف) — وهو حدٌّ **مُتحقَّق بالتساوي** على الست خلايا. النقص: **6.0–6.5 %** على cold-drug (يساوي `|E|` حرفياً لأن درجات الأدوية ثابتة) و**0.81–2.13 %** على cold-target (تفاوت درجات مجموعات الأهداف 68–1,020 يُنقذ معظم النقص لا كله). راجع § 8.2.4.
   **البديل المجاني (ميزانية 24.7 بالضبط):** `match_train_pairs: "exact_by_extra_entities"` — يُطابِق عدد الأزواج بإعطاء ذراع WARM كيانات إضافية (cold-drug: 46 ← 49 دواءً، +6.5 % تنوعاً؛ cold-target: 3–7 مجموعات أهداف إضافية، وهو أرخص بكثير لأن النقص هناك 1–2 % فقط). الثمن: الانحياز يصبح **ضد مصلحتنا علمياً** (ذراع WARM أكثر تنوعاً ⇒ أفضل ⇒ **تضخيم** مكوّن الحداثة `ν`)، ويجب الإفصاح عنه في عنوان الجدول. لذلك هو الخيار الثاني لا الأول.
   **خيار ثالث (هجين — الأفضل إن رفضت التجاوز الكامل):** ذراع COLD مُطابَقة على **cold-drug فقط** (3 خلايا = 33 دقيقة = **+0.55 ساعة**، إجمالي 25.3) حيث النقص 6 % كبير فعلاً، و`exact_by_extra_entities` على **cold-target** حيث النقص 1–2 % فقط فيكفيه 3–7 مجموعات إضافية وانحيازه ضئيل. هذا يوزّع الكلفة على موضع الحاجة الحقيقية.

11. **قرار المصمّم — انحراف § 2.3 البندان 2 و 3: مُعتمَد كما نُفِّذ.** التجميع على `drug_group` / `target_group` مع **إبقاء كل الأزواج** هو الصحيح، وليس دمج الكيانات ولا ضغط الخلايا بالوسيط: (أ) التجميع **شرط صحة** لا تحسيناً — بغيره يقف `ABL1(T315I)` في الاختبار و`ABL1` في التدريب بتسلسل متطابق بايتياً وكل فحوص المعرّفات تنجح؛ (ب) الدمج يحرّك العدد عن 30,056 / 118,254 ويُلغي كل المقارنة مع § 11؛ (ج) عدد الخلايا المُجمَّعة على Davis = **25,772 بالضبط** = رقم #39 بعد تنظيفه، فنكسب الاستشهاد به دون أن نتبنّى داتا سيت مختلفاً. حُدِّث § 2.3 ليطابق المنفَّذ، وأُضيف الاستثناء الواجب الإفصاح عنه: في التقسيم العشوائي (على مستوى الزوج) يمكن أن تنفصل قياسات الخلية الواحدة بين التدريب والاختبار — **5,508 زوجاً (18.3 %) على Davis و1,070 (0.9 %) على KIBA** معرَّضة لذلك، ويُذكر في القيود.

12. **قرار المصمّم — أرضية الضجيج صارت عنصراً في التصميم (§ 2.5).** الحد الأدنى الممكن لأي نموذج يرى (SMILES, تسلسل) فقط هو تباين التسميات داخل الخلية: **Davis 0.03223** (و**0.07124** على الجزء غير المبتور — صُحّح في التنقيح 3؛ الرقم 0.08413 كان كمية أخرى `MSE_floor^(full-opt)` تُحسب متوسطاتها من كامل الداتا سيت، وهي **ليست حدّاً أدنى** وتُستخدم مرجعاً لصف A6 فقط)، **KIBA 0.00092** — مقاسة محلياً اليوم. على Davis هذه ≈ **19 %** من أفضل MSE منشور في § 11.1 (0.1654)، أي أن خُمس الخطأ الذي يتنافس عليه المجال على Davis **غير قابل للإزالة أصلاً**. تُطبع في الجدول الرئيسي والشكل 1، ولها فقرة في النتائج وجملة في القيود. وعلى KIBA تُعرَض كمُهمَلة — لا يجوز تعميمها على الداتا سيتين.

13. **قرار المصمّم — كل عمود MSE يُطبع بجانبه المتنبئ الثابت** (Davis **0.8005** كامل / **1.0963** غير مبتور، KIBA **0.7005**؛ مقاسة محلياً، § 11.0) وأرضية الضجيج. بغير ذلك العمود غير مقروء على Davis حيث 69.64 % من التسميات عند pKd = 5، ونموذج ينهار إلى المنوال يبدو محترماً تحت cold-start.

### البنود الجديدة في التنقيح 4 (2026-12-08)

> البند **14 وحده** يحتاج قرارك (ميزانية). البنود 15–17 قرارات مصمّم مُثبَّتة في المتن.

14. **ميزانية الضبط والإجمالي: التقدير الجديد ≈ 35 ساعة GPU بـ `B=12` أو ≈ 30 ساعة بـ `B=8`، مقابل 25.8 التي اعتمدتها — يحتاج قرارك.**
   **أولاً تصحيح مهم:** قيل لي إن «أثقل خلية أخذت 132 ثانية بدل 18 دقيقة فالسقف قد لا يَلزم». **القياس يقول العكس:** المقيس فعلاً هو **8.26 ثانية/epoch**، والخلية توقفت عند epoch 16 **لأنها فشلت** (أدنى val كان epoch 1 صدفةً فأطلق patience). بميزانية البروتوكول نفسها (150 epoch) تكلّف الخلية `150 × 8.0 = 20.0 دقيقة` مقابل تقديري **18 دقيقة** — أي تقديري كان **متحفظاً بـ 11 % فقط، لا 8 أضعاف**. ولا يمكن استرجاع ساعة واحدة من تشغيل فاشل، لأن ذلك يعني أن نُموّل الميزانية من عدم تعلّم النماذج.
   **ما الذي رفع الميزانية فعلاً:** ميزانية محاولة الضبط كانت **38 epoch** والخلية الحقيقية تبلغ أفضلها عند **epoch 98** — أي أن TPE كان يرتّب الإعدادات بمقياس **ليس المقياس الذي تنشره الورقة**، وفي خلية تبلغ قمتها عند epoch 1 قد يختار «أسرع من يتنبأ بالمتوسط». لذلك رفعت المحاولة إلى الميزانية الكاملة (150، patience 15، أرضية 30 epoch) مع **مُقلِّم ASHA** يوفّر ~2.5× (§ 6.4).
   **خياراتك:**
   **(أ) الموصى به — `B = 12` كما هو مع المحاولات الكاملة ≈ 35 ساعة (+9، +36 %).** يشتري الشيء الوحيد الذي يجعل المقارنة المركزية قابلة للنشر: هدف ضبط يقيس ما تنشره الورقة.
   **(ب) وسط — `B = 8` لكل الإعدادات (التساوي محفوظ) ≈ 30 ساعة (+4، +16 %).** بحث أقل عمقاً على هدف **صحيح** — وهو أفضل من بحث أعمق على هدف خاطئ.
   **(ج) صفر كلفة — إبقاء سقف 38 epoch والإفصاح عن قياس epoch 98 كقيد.** 25.8 ساعة كما هي، **ولا أنصح به**: أول محكّم في مجلة تقييم سيسأل «على أي ميزانية اختَرتم المعاملات؟» والجواب سيكون «على ميزانية أثبتنا بأنفسنا أنها تقيس كمية أخرى».
   **وقبل أي رقم نهائي:** بوابة قياس 15 دقيقة (§ 9.0.3) — Davis **كلها غير مقيسة** وKIBA M1 غير مقيس، ولن أقدّر زمنهما بثقة. الرقم 35 نقطة وسط تُستبدل بالقياس.

15. **قرار المصمّم — أرضية 30 epoch قبل التوقّف المبكر (§ 6.5).** عيب في بروتوكولي كشفه القياس: patience 15 من أدنى نقطة صدفوية عند epoch 1 قتل الخلية عند epoch 16 **وخسارة التدريب لا تزال تهبط بحدّة (4.53 ← 0.943) ولم تهزم أرضية المتوسط على التدريب نفسه**. تشغيل كهذا لو نُشر كـ «انهيار البداية الباردة» لكان نتيجة مُصطنَعة من قاعدة توقّفنا لا من البيانات.

16. **قرار المصمّم — بروتوكول «النموذج عند الأرضية» (§ 8.4.1).** ثلاثة صفوف إلزامية جديدة في § 8.4 + تعريف الحدّ الفاصل: نموذج لا يهزم المتنبئ الثابت **على التحقق** يُبلَّغ **فشل تدريب** (حجر صحي: يخرج من الجدول الرئيسي ومن كل تفكيك A5) لا نموذجاً؛ وادعاء «المهمة مستعصية» مشروط بخمسة شروط مجتمعة (كل الإعدادات بما فيها RF وناسخ أقرب جار، وبعد أرضية § 6.5، وأغلبية محاولات الضبط، وأن تنجح الخلية نفسها تحت التقسيم العشوائي، وطبع الأرضيات) وبصياغة محصورة: «داخل فضاء بحثنا وميزانيتنا لم يهزم أي إعداد متنبئ المتوسط» — لا «المهمة غير قابلة للتعلم».

   > **تصحيح التنقيح 8 (J4) على صياغة هذا البند.** عبارة «يخرج من الجدول الرئيسي ومن كل تفكيك A5» كُتبت في التنقيح 4 يوم كان «العَلَم» و«الحذف» شيئاً واحداً. قاعدة G5 (التنقيح 6) فصلتهما: خلية **أقلية** الطيّات معلَّمة تنشر متوسط كل الطيّات مع عدد الطيّات المعلَّمة، وخلية **أغلبية** الطيّات هي وحدها التي لا تنشر متوسطاً وتخرج من تفكيك A5. المفردات الآن موحّدة في § 8.4.1 و § 8.4.2 الشرط 2. **لا يتغيّر أي رقم منشور بهذا التصحيح.**

17. **قرار المصمّم — كتم `ν_share` (§ 8.4.2).** `ν_share = 0.8696` في تشغيلات التحقق كان بسطه «نموذج يفشل في هزم المتوسط ناقص نموذج يهزمه» (ذراع COLD 1.1684 مقابل أرضية 1.1032). الشرط الجديد: **لا تُبلَّغ الحصة إذا لم تهزم كل الأذرع الثلاث المتنبئ الثابت على `E(k)`**، وشرط فاصل الثقة المُبوتسترَب على `T_E` **باقٍ** ومعطّل حتى يُكتب `src/stats.py`. و`ν`/`δ` تبقى بالقيم المطلقة مع علَم صريح في التعليق.

   > **إضافة التنقيح 8 (J3).** صار للبوابة **شرط سادس**: لا تُنشر الحصة إذا كان `δ < 0` عند التقدير النقطي، لأن النسبة حينها تتجاوز 1 ومتمّمها سالب — وهذا ليس «حصة» من شيء. أثره على الأرقام الحالية: **يحذف رقمين منشورين** (`davis/C2/C1b` 1.0319 و `kiba/C1/M3_mlp` 1.0244) ولا يضيف شيئاً. `ν` و `δ` و `T_E` والنسبة الخام تبقى كلها مطبوعة.
