# Experiment code — cold-start re-evaluation of deep DTA models on Davis and KIBA

Implements `design.md` (the approved protocol — it is the contract). Every file header
names the `design.md` clause it implements. Python: **the research environment only**

```
%USERPROFILE%\envs\research\Scripts\python.exe
```

## Ownership of files (two agents work in this tree)

| Owner | Files |
|---|---|
| `dataset-curator` | `src/data_prep.py`, `src/data_splits.py`, `src/data_leakage.py`, `src/data_eda.py`, `src/eda.py`, everything under `data/` |
| `ml-engineer` | `src/utils.py`, `src/metrics.py`, `src/data.py`, `src/models/`, `src/train.py`, `src/tune.py`, `src/a5_control.py`, `src/calibrate_r6.py`, `src/aggregate.py`, `src/run_all.py`, `src/config.yaml`, `tests/`, `runs/` |

**There is exactly one split generator (`src/data_splits.py`) and the modelling code
never creates a split.** It reads `data/splits/*.json`, verifies them against
`data/splits/MANIFEST.sha256` before every run, and aborts on any mismatch. Two
generators would silently break the "folds identical across all settings" guarantee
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
plus `a5-colddrug` / `a5-coldtarget` (3 folds) and `published6` (the R6 calibration).

## Order of operations

```
1  python tests\run_checks.py                     # unit tests (pytest not installed)
2  python src\run_all.py --dry-run                # print the plan
3  python src\run_all.py --blocks preflight       # checksum + test gate
4  python src\run_all.py --blocks hpo             # Optuna TPE, B = 12 per cell
5  python src\run_all.py --blocks cheap           # M3/C1a/C1b/C2/C3/Z1/Z2 everywhere
6  python src\run_all.py --blocks davis_deep kiba_deep
7  python src\run_all.py --blocks a5 r6 aggregate
```

or simply `python src\run_all.py` for all of it (resumable: a cell with a
`metrics.json` is skipped, so an interrupted overnight batch just gets restarted).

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
                     breakdowns, the non-censored (pKd > 5) block, cost, truncation stats
predictions.parquet  pair_id, drug_id, target_id, y, y_pred, is_censored, split
train_log.csv        per-epoch train/val MSE, lr, seconds
stdout.log           the run log
ci_validation.json   O(n log n) CI == brute-force O(n²) on a 2,000-pair subsample
split_audit.json     the train-time leakage assertions of design 4.1
best.pt              first fold of each cell only
```

Aggregation is a single script: `python src\aggregate.py` → `results/all_runs.parquet`,
`results/per_fold.csv`, `results/main_table.csv`. Every row carries its `run_id`.

## Three measured facts the code enforces

* the label `y` stays **float64** end to end — float32 merges 62 of KIBA's 2,884
  distinct values into ties and would silently change the denominator `Z` of the
  pinned CI definition (`design.md` § 1.3);
* SMILES are canonicalised **before** truncation (Davis: 4.41 % of the distributed
  strings exceed 85 characters, 0 % of the canonical ones do);
* truncation is not free and its cost is written into every `metrics.json`
  (Davis @1200: 13.80 % of targets, mean 260.6 residues lost; KIBA @1000: 19.21 %,
  mean 377.3) for the limitations section.

## Known deviations from `design.md`

1. **A5 (§ 8.2) is internally inconsistent** — it requires both the parent cold
   fold's training pool and an exactly matched training-pair count, which carving
   test+val out of that pool cannot deliver (Davis cold-drug: 13,942 of 20,332 pairs
   = 0.6857). The manifests record `SIZE_MATCH_EXACT: false` with the achieved ratio;
   `a5_control.py` propagates it, refuses folds below
   `a5.min_acceptable_train_pair_ratio`, and reports the § 8.2 decomposition as
   specified **plus** a clearly labelled extra diagnostic (the same trained control
   model also evaluated on the parent cold fold's test block, which gives a novelty
   gap at matched training size). `experiment-designer` is repairing the definition;
   nothing about the matching is hard-coded here.
2. **Fold ids are zero-based** (as produced by `data_splits.py`), so the seed formula
   `1000 × fold + setting_index` yields fold 0 seeds in 0…8.
3. **HPO has 42 cells, not 36** (504 trials, not 432), because `C1b` is a seventh
   tunable setting. The two extra cells per dataset × regime are CPU-only forests, so
   the GPU budget of § 9.2 is unchanged.
4. **The R6 published-fold manifest** is written to `data/splits_r6/`, not into
   `data/splits/`, so the curator's `MANIFEST.sha256` stays authoritative. Its
   protocol (train = published training folds 1–4, val = fold 5, test = the published
   test fold) is a documented reading of the release, which prescribes none.
5. **`pytest` is not installed**; `tests/run_checks.py` runs the same test files
   through a small shim (`tests/_minipytest.py`). Install pytest and the files run
   unchanged.
