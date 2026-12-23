# Experiment code — cold-start re-evaluation of deep DTA models on Davis and KIBA

This repository is the code and provenance record for a study that re-evaluates deep
drug–target affinity models on the Davis and KIBA benchmarks under entity-grouped
random, cold-drug and cold-target splits at an equal tuning budget. It accompanies a
manuscript under submission; the citation will be added here when the paper has a DOI.

**What is here, and what is not.** The code, the split manifests, the protocol
(`design.md`) and the test suite are here. The Davis and KIBA data are not: no affinity
value, SMILES string or protein sequence is redistributed. `data/splits/*.json` records
entity identifiers, fold assignments and the parameters that produced them, and is
useless without the upstream data, which `data/data-card.md` traces to its sources.
Figures and run outputs are not committed either — `results/figures/` and `runs/` are
ignored by design, so that the code rather than its products carries the attribution.
Licence: MIT, with the note in `LICENSE` about what it can and cannot cover.

**Reading the history matters more here than in most repositories.** Several published
estimates in the paper were superseded during the work, one architecture was demoted
after a calibration check against its publishers' own figures failed, and three
components of the confound control were withdrawn. The commit history is the only
record of what those were and why they changed, and each run directory stores the
commit hash and manifest digest it ran under. For that reason the history has not been
rewritten and must not be: rewriting it would change every commit hash and break the
link between each published number and the code that produced it. The commits are
authored under agent names because the work was carried out with AI assistance, which
the manuscript discloses; the scientific decisions, recorded with their dates in the
project's profile, are the author's.

---

Implements `design.md` (the approved protocol — it is the contract). Every file header
names the `design.md` clause it implements. Python: **the research environment only**

```
%USERPROFILE%\envs\research\Scripts\python.exe
```

## Ownership of files (two agents work in this tree)

| Owner | Files |
|---|---|
| `dataset-curator` | `src/data_prep.py`, `src/data_splits.py`, `src/data_leakage.py`, `src/data_eda.py`, `src/eda.py`, everything under `data/` except the four A5 manifests |
| `ml-engineer` | `src/utils.py`, `src/metrics.py`, `src/data.py`, `src/models/`, `src/train.py`, `src/tune.py`, `src/a5_control.py`, `src/noise_ceiling.py`, `src/calibrate_r6.py`, `src/aggregate.py`, `src/run_all.py`, `src/config.yaml`, `configs/a5.json`, `tests/`, `runs/` |

**Split generators (`design.md` R10).** `src/data_splits.py` is authoritative for the
six main manifests; `src/a5_control.py --build` is authoritative for the four A5
manifests; `src/splits.py` is deleted and must not come back. Everything else only
*reads* `data/splits/*.json` after verifying `data/splits/MANIFEST.sha256`, and aborts
on any mismatch or on any manifest carrying `SUPERSEDED_BY`. Two generators for the
same split would silently break the "folds identical across all settings" guarantee
that every paired statistic in `design.md` § 7 rests on.

## Settings (`design.md` § 3 + researcher decisions 3 and 4)

| id | what it is |
|---|---|
| `M1_deepdta` | DeepDTA: CNN over SMILES characters × CNN over the sequence |
| `M2_graphdta` | GraphDTA: GIN over the RDKit molecular graph × CNN over the sequence |
| `M3_mlp` | MLP on ECFP4 ‖ AAC |
| `C1a_rf_ecfp` | Random Forest on ECFP4 (the locked scope taken literally: no target view) |
| `C1b_rf_ecfp_aac` | Random Forest on ECFP4 ‖ AAC (information-matched to M3) |
| `C2_ligand_only` | the MLP with the entire target view removed |
| `C3_target_only` | the MLP with the entire drug view removed |
| `Z1_constant` | constant predictor `ŷ = mean(y_train)` — the MSE floor |
| `Z2_nn_copy` | nearest-neighbour copier (Tanimoto on drugs, alignment identity on targets) |

Regimes: `random`, `colddrug`, `coldtarget` (5 folds each, **fold ids are zero-based**),
plus `a5-C1` / `a5-C2` (3 folds, `--arm cold|warm` required) and `published6` (R6).

## A5 — three arms on one shared evaluation set (`design.md` § 8.2, revision 2)

For each parent cold fold `k`: `E(k) = test(cold k) ∩ test(random k)` is the shared
evaluation set and `V(k) = val(cold k)` the shared validation set. Three training
conditions are scored on exactly `E(k)`:

| arm | training pairs | evaluated entities seen? | cost |
|---|---|---|---|
| `cold` | parent cold training pairs, subsampled to `N*` | no | free where the deficit ≤ `cold_arm_reuse_tolerance_frac` (all of KIBA) |
| `warm` | `S(k) ∪ pairs(fillers)`, subsampled to `N*` | yes | 1 run per cell |
| `full` | the parent random fold's training pairs | yes | free (re-analysis of the main-grid run) |

`cold` and `warm` are matched exactly on training-pair count, distinct grouping
entities, other-side coverage, validation set, evaluation set and hyperparameters
(both reuse the parent cold regime's HPO configuration — no new HPO), so
`ν + δ = T_E` is an exact identity; `assert_identity` in `configs/a5.json` makes a
residual above `identity_tolerance` fail the aggregation. `T_E` is **not** the main
table's between-regime gap — a reconciliation column shows `MSE_cold` on the full cold
test fold beside `MSE_cold(E)`.

All A5 parameters live in **`configs/a5.json`** (`design.md` § 8.5.2). Every one of
them is either honoured or raises on a non-default value, and
`tests/test_a5.py::test_every_a5_parameter_is_actually_consulted` proves it
*behaviourally* (it rebuilds a fold with changed values and asserts the manifest
changes or the build fails) rather than by grepping the source. The old
`*_ctrl-C*_k3.json` manifests stay on disk stamped `SUPERSEDED_BY`, are refused by the
loader, and `data_splits.py` no longer contains the generator that produced them.

```
python src\a5_control.py --dry-run     # the design 8.2.4 feasibility table
python src\a5_control.py --build       # the four manifests + audits + MANIFEST.sha256
python src\a5_control.py --run --decompose
```

## Order of operations — the launch sequence

Run from `experiment\`, with
`$env:USERPROFILE\envs\research\Scripts\python.exe` as `python`. **Never pass
`--allow-dirty`**: it does not fix a dirty tree, it removes the attribution that makes
the results citable. A tracked-artefact block (`noise`, `a5_manifests`) may never share
a command with a training block — the runner refuses and prints the split for you.

**Stage 0 — smoke-run the sequence itself (one minute, MANDATORY, `design.md` § 12).**
The first launch attempt died in its first minute because the *workflow* had never been
run, only the code. So:

```powershell
git status --porcelain                                   # must print NOTHING
python tests\run_checks.py                               # expect "167 passed, 0 failed, 1 skipped"
python src\run_all.py --progress                         # expect "TOTAL x/342"
python src\run_all.py --blocks hpo cheap --dry-run        # must print a plan, not ABORT
```

A reviewer, or the researcher on another machine, starts from a clone with **no data
and no runs**, so the suite has to pass there too. Checked the only way that proves it
(not part of the one-minute rehearsal; run it before handing the package over):

```powershell
git clone . <scratch>\experiment
python <scratch>\experiment\tests\run_checks.py
# expect: 133 passed, 0 failed, 35 skipped
#   34 skips = data\processed\*.parquet absent (regenerate with src\data_prep.py)
#    1 skip  = runs\ empty, so there is no stale run to hunt
```

Two policies follow, both enforced by tests: **`runs/` is never committed** (provenance
lives in each run's `config.json` — the commit, the manifest SHA-256 and the
processed-data digests), and a test that needs the processed data or a run artefact
**skips with its reason** instead of failing — while the real data check,
`--blocks preflight`, has no skip path at all and runs on the machine that trains.

| # | command | measured cost | success looks like | commit after? |
|---|---|---|---|---|
| 1 | `python src\run_all.py --blocks preflight noise` | ~2 min | `MANIFEST ok`, tests pass, `noise ceiling written` | **yes** — `noise_ceiling.json` is tracked |
| 2 | `python src\run_all.py --blocks a5_manifests` | ~1 min | 12 fold-cells `ALL_CHECKS_PASS=True` | **yes** — `data/splits/*_a5-C*_k3.json` + `MANIFEST.sha256` are tracked |
| 3 | `python src\run_all.py --blocks hpo` | **9.99 GPU h** (42 cells × 12 trials) | per cell `best val MSE …`; log never says `short` | no (everything it writes is ignored) |
| 4 | `python src\run_all.py --blocks cheap` | **1.52 GPU h + 0.71 CPU h** (210 runs) | `210/210` in `--progress`, `TRAINING FAILURE` only where a control genuinely fails | no |
| — | **checkpoint:** `python src\run_all.py --blocks aggregate` then read `main_table.csv` | ~1 min | one row per complete cell; floors and ceilings populated | no |
| 5 | `python src\run_all.py --blocks a5` | **5.55 GPU h** (48 WARM + 24 matched COLD) | `identity_residual = 0.0`; the § 8.4.2 gate prints a verdict | no |
| 6 | `python src\run_all.py --blocks davis_deep kiba_deep` | **10.79 GPU h** (60 runs; KIBA dominates at 5.3–8.0 s/epoch vs 1.7–2.3 on Davis) | `60/60`; `cudnn.benchmark` on, bf16 | no |
| 7 | `python src\run_all.py --blocks r6 aggregate` | **0.72 GPU h** + ~2 min | `r6_calibration.json` written; aggregate prints `342 rows from 342 runs` | no |

**Measured total 28.57 GPU h + 1.43 CPU h** (`results/budget_estimate.json`, the
orphan-inclusive conservative figure; 16.28 h if the measured early stopping holds,
which is a hope, not a plan). Stage 3 and stage 6 are the overnight ones.

Everything is resumable: a cell whose `metrics.json` exists at the same code commit and
the same inputs is skipped, so re-issuing the identical command after an interruption,
a reboot or a crash simply continues. `--progress` at any time prints
`block done/total`. `B` lives in `config.yaml` (`tuning.n_trials`), not on the command
line, so it cannot differ between cells; `--progress` prints the value it read.

A5 is deliberately **not** last: its five-condition gate has never produced a positive
verdict on real data, and a failure there needs to surface before the deep block eats
eleven hours.

One cell on its own:

```
python src\train.py --dataset davis --regime colddrug --fold 0 --setting M1_deepdta
python src\train.py ... --quick          # 1 epoch on a 1,500-pair subsample
```

## The git gate

`experiment/` is a git repository. **Any runner refuses to start when
`git status --porcelain` is non-empty**, so every number is attributable to a commit;
the short hash is part of every `run-id` and the full hash is in `config.json`.
`--allow-dirty` exists for debugging only and stamps `"dirty": true` into the run.
Never `git push` without the researcher's request.

## Run directory (`design.md` § 9.6)

`runs/<dataset>_<regime>_f<fold>_<setting>_<timestamp>_<git7>/`

```
config.json          resolved params, manifest path + SHA-256, git hash, seed, data provenance
env.json             python / torch / cuda / rdkit / sklearn versions, GPU, driver
metrics.json         MSE RMSE MAE CI τ-b Pearson Spearman r_m², per-target & per-drug
                     breakdowns, the non-censored (pKd > 5) block, cost, truncation
                     stats, and `reference_levels` (the constant-predictor MSE of the
                     SAME evaluation set + the design 2.5 noise floor / CI ceiling)
predictions.parquet  pair_id, drug_id, target_id, y, y_pred, is_censored, split
train_log.csv        per-epoch train/val MSE, lr, seconds
stdout.log           the run log
ci_validation.json   O(n log n) CI == brute-force O(n²) on a 2,000-pair subsample
split_audit.json     the train-time leakage assertions of design 4.1
best.pt              first fold of each cell only
```

Aggregation is a single script: `python src\aggregate.py` → `results/all_runs.parquet`,
`results/per_fold.csv`, `results/main_table.csv`. Every row carries its `run_id`.

## Two reporting rules the code enforces structurally (`design.md` § 11.0)

Every MSE row carries, **as mandatory columns**, the constant-predictor MSE of the
same evaluation set and the irreducible noise floor; `aggregate.py` refuses to
aggregate a run that lacks them. Measured levels (regenerated by
`python src\noise_ceiling.py` → `results/noise_ceiling.json`):

| level | Davis (all) | Davis (pKd > 5) | KIBA |
|---|---|---|---|
| constant predictor | 0.8005 | 1.0963 | 0.7005 |
| noise floor `MSE_floor` (§ 2.5, the published bound) | 0.03223 | **0.07124** | 0.00092 |
| `MSE_floor^(full-opt)` — A6 reference, **not** a bound, never "irreducible" | — | 0.08413 | — |

Davis duplicate-input leakage of the random split: 5,508 pairs (18.33 %) sit in
multi-measurement cells; ≈ 17.3–17.7 % of each random test fold has its cell
straddling the boundary (KIBA: 1,070 pairs, 0.90 %). Those numbers go to Limitations
and are written to `results/duplicate_input_leakage.json`.

## Three measured facts the code enforces

* the label `y` stays **float64** end to end — float32 merges 62 of KIBA's 2,884
  distinct values into ties and would silently change the denominator `Z` of the
  pinned CI definition (`design.md` § 1.3);
* SMILES are canonicalised **before** truncation (Davis: 4.41 % of the distributed
  strings exceed 85 characters, 0 % of the canonical ones do);
* truncation is not free and its cost is written into every `metrics.json`
  (Davis @1200: 13.80 % of targets, mean 260.6 residues lost; KIBA @1000: 19.21 %,
  mean 377.3) for the limitations section.

## Known deviations from `design.md` (revision 2)

1. **Davis C2 / KIBA WARM capacities differ from the § 8.2.4 table.** `--dry-run`
   reproduces Davis C1 exactly (|E| 1265/1224/1319, `N*` 19067/19108/19013, deficit
   6.22/6.02/6.49 %) and reproduces `|E|` and `N_parent` for all 12 fold-cells, but
   the WARM capacity of the degree-heterogeneous cells comes out differently:
   Davis C2 20369/20286/20165 (deficit 0.81/1.22/2.13 %) against the document's
   20505/20694/19757 (0.15/0.00/4.11 %), and KIBA's capacities differ too without
   changing anything (both readings leave `N* = N_parent`, deficit 0.00 %). Under the
   § 8.2.1 constraints (fillers ⊂ `U_tr(k)`, `|F| = |U_tr| − |U_te|`, coverage first
   then descending degree) 20369 is the maximum achievable on Davis C2 fold 0, so the
   document's 20505 is not reachable; neither pool `U_tr` nor `U_tr ∪ U_va`
   reproduces the document's three values. **Consequence:** all three Davis C2 folds
   exceed `cold_arm_reuse_tolerance_frac` and need a trained COLD arm, so matched-COLD
   runs are **24** (6 Davis fold-cells × 4 settings), not the 16 of § 8.2.5 — roughly
   +0.3 GPU h. `experiment-designer` should confirm which derivation is intended.
2. **Fold ids are zero-based** (as produced by `data_splits.py`), so the seed formula
   `1000 × fold + setting_index` yields fold 0 seeds in 0…8; A5 adds an arm offset,
   making the seed a function of (fold, setting, arm) as § 8.2.3 requires.
3. **HPO has 42 cells, not 36** (504 trials, not 432), because `C1b` is a seventh
   tunable setting. The two extra cells per dataset × regime are CPU-only forests, so
   the GPU budget of § 9.2 is unchanged.
4. **Fold 0 is both the tuning fold and a reported evaluation fold** (audit MAJOR-8).
   `tune.py` tunes on the first fold's *validation* set and `run_all` then reports that
   fold's *test* metric alongside folds 1–4. There is no test leakage (val and test are
   disjoint, and under the cold regimes the validation entities are themselves unseen),
   but fold 0 carries a selection advantage the other four do not, and the 5-fold
   mean ± SD mixes the two. Methods must say so, and Results should carry the free
   sensitivity line "fold 0 vs the mean of folds 1–4" per cell.
5. **Run-id layout:** `_{arm}` is inserted after the fold exactly as § 9.6 requires
   (`davis_a5-C1_f0_warm_M3_mlp_<ts>_<git7>`).
6. **`r_m²` uses `sqrt(|r² − r0²|)`** where § 1.5 writes `sqrt(r² − r0²)`; the absolute
   value is what the DeepDTA/Roy reference implementation does, which is the whole
   point of the column (comparability), and it avoids NaN when the through-origin fit
   beats the with-intercept fit. One footnote in the paper.
7. **`src/stats.py` and the figure generators do not exist yet** (audit MAJOR-7). They
   are pure re-analysis of the saved `predictions.parquet`, so they do not block the
   grid, but **no result may be written up before they exist**.
8. **The R6 published-fold manifest** is written to `data/splits_r6/`, not into
   `data/splits/`, so the curator's `MANIFEST.sha256` stays authoritative. Its
   protocol (train = published training folds 1–4, val = fold 5, test = the published
   test fold) is a documented reading of the release, which prescribes none.
9. **`pytest` is not installed**; `tests/run_checks.py` runs the same test files
   through a small shim (`tests/_minipytest.py`). Install pytest and the files run
   unchanged.

## Tuning protocol (`design.md` § 6.4 / § 6.5, revision 4)

| element | value | key |
|---|---|---|
| trials per cell | `B = 12`, every setting | `tuning.n_trials` |
| trial epoch budget | **150 — identical to the final run** | `tuning.epoch_fraction: 1.0` |
| trial patience | **15 — identical to the final run** | `tuning.patience` |
| epoch floor before early stopping can fire | **30**, trials *and* final runs | `training.min_epochs_before_early_stop` |
| pruner | **ASHA**, `min_resource = 30`, `reduction_factor = 3` | `tuning.pruner` |
| KIBA trial subsample | **1.0 (cancelled)** | `tuning.kiba_train_subsample` |

The epoch floor exists because a measured KIBA GraphDTA cell was killed at epoch 16
from a spurious epoch-1 validation minimum while its training loss was still falling
steeply and had not yet beaten the constant predictor on the data it was fitting — an
unconverged optimisation that the stopping rule itself manufactured. Each HPO cell
logs trials completed / pruned / failed and epochs consumed for the mandatory
supplement table.

## Measured facts worth knowing before the grid runs

All of these come from committed artefacts, not from estimates:

| fact | source |
|---|---|
| per-epoch rates for all 16 (dataset × setting) cells; KIBA M2 = 8.047 s/epoch → 20.12 min at the 150-epoch budget (§ 9.1 estimated 18) | `results/time_calibration.json` |
| KIBA Random Forest fits in **73 s**, not the estimated 30 min | same |
| ASHA consumes **441 of 1800 allowed epochs (0.245)** on the worst-behaved cell — a ~4.1× saving | `results/hpo_asha_calibration.json` |
| measured total: **25.82 GPU h at `B = 12`**, 23.40 at `B = 8` (26.65 / 23.96 with the orphan-trial epochs counted) | `results/budget_estimate.json`, `_B8.json` |
| a cold-regime run uses ~45 % of the epoch budget, a random-regime run ~94 % (Davis M3, 4 runs) | `budget_estimate.json → early_stopping_evidence` |

**Measured note on hyperparameters, not a result (one cell only).** Tuning
`kiba / cold-target / GraphDTA` under the § 6.4 rules selected
`lr = 1.32e-4, gin_hidden = 64` and reached validation MSE **0.4692**, against
**0.6687** for the published default `lr = 1e-3` — i.e. the default learning rate is
**7.6× too high** for this cell, and the "collapse" seen with defaults was largely an
optimisation artefact. One cell is not evidence about the benchmark; it is evidence
that untuned numbers must not be interpreted, which is what § 6 already says.

## Interpretation gates (`design.md` § 8.4.1 / § 8.4.2) — code, not prose

* **§ 8.4.1 training-failure quarantine.** A run that does not *strictly* beat
  `mean(y_train)` on its own **validation** set, or whose best epoch is the first while
  its training loss was still falling, is flagged `training_failure` at run time. Such
  rows are **excluded** from `main_table.csv` and from every A5 decomposition, listed
  by name in `results/aggregate_integrity.json` and written to
  `results/training_failures.csv`. They are results about the protocol, not about the
  models.
* **§ 8.4.2 `ν_share` gate.** `ν_share` is published only if (1) all three arms
  strictly beat the constant predictor on `E(k)`, (2) no arm is quarantined, (3) the
  bootstrap CI on `T_E` is away from zero, and (4) `identity_residual < 1e-9`.
  **Condition 3 needs `src/stats.py`, which does not exist yet, so `ν_share` is `null`
  in every table today** and `nu_share_suppressed_reason` says why. `ν` and `δ` keep
  their absolute values with explicit per-arm flags, so a training-failure difference
  can never be read as a novelty effect.

## Which `results/` files are committed, and why it matters for the git gate

The design 9.6 gate is re-checked by **every single run**, so any file that Git tracks
and a batch rewrites becomes a stop in the middle of a 28-hour run. `results/` is
therefore split in two, by **when the file is written**:

| written | files | tracked? |
|---|---|---|
| mid-batch, after every cell | `hpo_selected.json` (`tune.py`), `run_all_status.json` (`run_all`), `runs/**` (`train.py`) | **ignored** |
| start of a batch | `manifest_verification.json` (`run_all` preflight) | **ignored** |
| end of a block | `a5_decomposition*.csv/json`, `r6_calibration.json`, and every `aggregate` table (`all_runs.parquet`, `per_fold.csv`, `main_table.csv`, `aggregate_integrity.json`, `training_failures.csv`, `duplicate_input_leakage.json`) | **ignored** |
| one-off reference measurements | `noise_ceiling.json`, `time_calibration.json`, `hpo_asha_calibration*.json`, `parallel_*.json`, `budget_estimate*.json`, `a5_decomposition_VERIFY.csv`, `leakage_*`, `eda_stats.json` | **committed** |
| split artefacts | `data/splits/**` (including the four `*_a5-C*_k3.json`) | **committed** |

Attribution does not depend on the ignored files: every number's provenance lives in
the run's own `config.json` (git commit, manifest SHA-256, processed-data digests,
resolved params, `params_source`, `hpo_cell` trial counts) and in
`runs/hpo/<cell>/{selected.json,study.db}`.

Consequently **a block that writes a tracked file may not share a command with a
training block**: `run_all.py` refuses `--blocks noise … hpo` (and
`a5_manifests … a5`) up front and prints the two commands to run instead. The runner
deliberately does **not** commit by itself — an automatic commit would create a code
version nobody reviewed, which is the opposite of what the gate is for.

**Mandatory before any long launch (`design.md` § 12, added after the first launch
attempt died in its first minute): smoke-run the command sequence itself.** The code
had been audited four times; the *workflow* had never been run. One minute:

```powershell
python src\run_all.py --progress
python src\run_all.py --blocks hpo cheap --dry-run     # must print the plan, not abort
python src\run_all.py --blocks noise --dry-run
```

## Safety gates (every one of these aborts, none warns)

| gate | where |
|---|---|
| dirty git tree | `utils.require_clean_repo` at the start of every run and batch |
| `data/splits/MANIFEST.sha256` mismatch, or a manifest carrying `SUPERSEDED_BY` | `data.verify_manifest_checksums`, `data.read_manifest` |
| `data/processed/MANIFEST.sha256` mismatch (the parquets the manifests index into, plus the similarity matrices) | `data.verify_processed_checksums` |
| missing / short / quick HPO cell | `run_all.resolve_params`, `tune.main` (`budget_equal`) |
| `--allow-untuned` laundering a degraded study as `hpo` | `resolve_params` returns `hpo_short` / `hpo_quick` and carries `n_trials_complete` |
| tuned and untuned folds of the **same** setting in one table | `aggregate.check_table_integrity` (per `(dataset, regime, setting)`, exempting `Z1`/`Z2`) |
| a row produced on a dirty tree entering a table | `aggregate.check_table_integrity` (`--allow-dirty-rows` to override) |
| a later `_QUICK` run evicting a real result | `quick` is part of `aggregate.CELL_KEYS` |
| a stale resume record from another commit / manifest / params | `aggregate.cell_is_done(..., git_commit, manifest_sha256, params_hash)` |
| a removed A5 config key reappearing (`tolerance_pp`, `match_distinct_entities`) | `a5_control.build_fold` |
| COLD and WARM A5 arms with different hyperparameters | `a5_control.run_block` (before) and `decompose` (after) |
| an A5 manifest with any `matching` flag false | `data.load_fold`, `a5_control.run_block` |
| an arm whose `source` is `reuse_main_grid` being retrained | `data.load_fold` |
| an arm not scored on exactly `E(k)` | `a5_control._mse_on` |
| `identity_residual > identity_tolerance` | `a5_control.decompose` |
| a run without `reference_levels` | `aggregate._row_from` |
| duplicated cells, mixed quick/full, mixed `params_source`, mixed commits | `aggregate.check_table_integrity`, `run_all` (`--allow-mixed-commits`) |
| rewriting existing split manifests | `data_splits.py --overwrite`, `a5_control.py --overwrite` |

## Parallel execution (researcher-approved)

`python src\run_all.py --parallel N` runs N cells as separate processes;
`config.yaml runtime.max_parallel_runs` holds the default, which is **1**: the
measured calibration shows memory headroom for six workers but **73 % GPU utilisation
from a single process**, so a second worker buys little while adding a second
uncontrolled source of run-to-run variation on top of `cudnn.benchmark = True`. Raise
it only on a measured speedup. The
shared artefacts — molecular-graph cache, ECFP/AAC caches, Optuna SQLite studies — are
built once before the fan-out *and* protected by `utils.file_lock`, because two
processes writing one of those files corrupt it silently. Every run records
`parallel.workers` in its `config.json`: with `cudnn.benchmark = True` results are not
bit-wise reproducible, so a replicator is entitled to know the concurrency. The
measured peak VRAM / RAM / wall time of the heaviest real cell is in
`results/parallel_calibration.json` — the concurrency was chosen from that
measurement, never from a smoke test.
