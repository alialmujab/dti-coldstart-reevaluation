"""
run_all.py -- the runner for the whole experiment grid (design.md 9.2 and 12).

Blocks, in the order design 12 prescribes (names are the --blocks arguments):

  preflight  git gate + the metric unit tests + data presence + VERIFICATION of
             data/splits/MANIFEST.sha256 against the manifests on disk
  noise      src/noise_ceiling.py -> results/noise_ceiling.json (design 2.5, 8b).
             No GPU. Must run before `aggregate`, which prints its numbers.
  hpo        equal-budget tuning, B = 12 per cell, re-tuned per regime (design 6)
  cheap      main grid for the cheap settings first -- M3, C1a, C1b, C2, C3, Z1, Z2
             across every cell, so the pipeline is validated before any expensive run
             (design 12, hand-off 5)
  davis_deep main grid, Davis, M1 + M2                        (hand-off 7)
  kiba_deep  main grid, KIBA,  M1 + M2                        (hand-off 8)
  a5_manifests  src/a5_control.py --build: the four design 8.5.1 manifests, the
             SUPERSEDED_BY stamps on the old ctrl files and a regenerated
             MANIFEST.sha256                                       (hand-off 9a)
  a5         the three-arm confound control: WARM everywhere + matched COLD where the
             deficit exceeds the tolerance; FULL and KIBA-COLD are re-analyses of
             saved predictions, then the decomposition                (hand-off 9b)
  r6         the calibration replication on the published folds (hand-off 10)
  aggregate  results/all_runs.parquet, per_fold.csv, main_table.csv (design 9.6)

THIS RUNNER NEVER CREATES A SPLIT. The manifests in `data/splits/` are produced once
by `src/data_splits.py` (dataset-curator) and are read-only here; the preflight block
verifies every one of them against `data/splits/MANIFEST.sha256` and refuses to start
on any mismatch. A second split generator would silently break the "folds identical
across all settings" guarantee on which every paired statistic of design 7 depends,
which is why there is exactly one.

Properties:
  * RESUMABLE -- a cell whose metrics.json already exists is skipped, so an
    interrupted overnight batch can simply be restarted;
  * one cell failure does not abort the grid; failures are collected in
    results/run_all_status.json and re-tried on the next invocation;
  * the git gate runs ONCE at the start: every run in the batch is attributed to the
    same commit (design 9.6).

Full grid, as this runner enumerates it (verify with --dry-run):
  cheap      7 settings x 2 datasets x 3 regimes x 5 folds = 210 runs
             (of which 30 are CPU forests and 60 are the two analytic references,
              which cost seconds; design 9.2 counts 180 runs because it predates
              researcher decisions 3 and 4, i.e. C1b, Z1 and Z2)
  deep       2 settings x 2 datasets x 3 regimes x 5 folds =  60 GPU runs
  HPO        42 cells x 12 trials = 504 trials (36 cells / 432 trials in design 9.2;
             the 6 extra cells are the CPU-only C1b forests)
  A5         48 WARM runs (4 settings x 2 datasets x 2 controls x 3 folds) + the
             matched-COLD runs on the fold-cells whose deficit exceeds
             `cold_arm_reuse_tolerance_frac` (design 8.2.5 expects 16 Davis runs;
             `a5_control.py --dry-run` prints the number this code actually derives)
  R6         2 settings x 2 datasets                        =   4 GPU runs
i.e. 202 GPU runs, about 25.4 GPU hours (design 9.2 after revision 2), with roughly
19.5 CPU hours of forests running concurrently.

CLI:
    python run_all.py --dry-run                   # print the plan, run nothing
    python run_all.py --blocks preflight cheap    # one block at a time
    python run_all.py                             # everything, resumable
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import utils
from utils import CFG, repo_path, write_json

import aggregate as agg
import data as datamod

CHEAP = ["M3_mlp", "C1a_rf_ecfp", "C1b_rf_ecfp_aac", "C2_ligand_only",
         "C3_target_only", "Z1_constant", "Z2_nn_copy"]
DEEP = ["M1_deepdta", "M2_graphdta"]
NO_HPO = ["Z1_constant", "Z2_nn_copy"]
BLOCKS = ["preflight", "noise", "hpo", "cheap", "davis_deep", "kiba_deep",
          "a5_manifests", "a5", "r6", "aggregate"]


def plan_main_grid(datasets, settings, regimes, splits_dir=None) -> list[tuple]:
    """Enumerate cells from the FOLD IDS PRESENT IN THE MANIFESTS (zero-based)."""
    cells = []
    for ds in datasets:
        for regime in regimes:
            for fold in datamod.fold_ids(ds, regime, splits_dir):
                for setting in settings:
                    cells.append((ds, regime, fold, setting))
    return cells


def run_cells(cells, hpo, quick, allow_dirty, status, log, splits_dir=None,
              processed_dir=None, run_root=None):
    import train as trainmod

    done = agg.completed_cells(run_root)
    for (ds, regime, fold, setting) in cells:
        key = (ds, regime, fold, setting, None)      # main-grid runs have no arm
        if key in done and not quick:
            log.info("skip (done): %s", key)
            status["skipped"].append(list(key))
            continue
        params = None
        if setting not in NO_HPO and hpo:
            cell = f"{ds}_{regime}_{setting}"
            if cell in hpo:
                params = hpo[cell]["best_params"]
            else:
                log.warning("no HPO entry for %s -- using published defaults "
                            "(design 6 equal-budget guarantee NOT satisfied)", cell)
        t0 = time.perf_counter()
        try:
            res = trainmod.run_one(ds, regime, fold, setting, params=params,
                                   quick=quick, allow_dirty=allow_dirty,
                                   run_root=run_root, splits_dir=splits_dir,
                                   processed_dir=processed_dir)
            status["completed"].append({"cell": list(key), "run_id": res["run_id"],
                                        "seconds": round(time.perf_counter() - t0, 1)})
        except SystemExit:
            raise
        except Exception as exc:
            log.error("FAILED %s: %r", key, exc)
            status["failed"].append({"cell": list(key), "error": repr(exc),
                                     "traceback": traceback.format_exc()[-2000:]})
        write_json(repo_path("results") / "run_all_status.json", status)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the full grid (design 9.2 / 12).")
    ap.add_argument("--blocks", nargs="+", default=BLOCKS, choices=BLOCKS)
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--regimes", nargs="+", default=CFG["runtime"]["regimes"])
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 1 epoch on a subsample, runs tagged _QUICK")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    a = ap.parse_args(argv)

    log = utils.get_logger("run_all", repo_path("runs") / "run_all.log")
    status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "blocks": a.blocks,
              "completed": [], "failed": [], "skipped": []}

    if a.dry_run:
        total = 0
        for name, settings in (("cheap", CHEAP), ("deep", DEEP)):
            cells = plan_main_grid(a.datasets, settings, a.regimes, a.splits_dir)
            log.info("%s block: %d runs", name, len(cells))
            total += len(cells)
        log.info("HPO cells: %d (7 tunable settings x %d datasets x %d regimes), "
                 "%d trials each", 7 * len(a.datasets) * len(a.regimes),
                 len(a.datasets), len(a.regimes), CFG["tuning"]["n_trials"])
        try:
            import a5_control

            a5cfg = a5_control.load_a5_config()
            tab = a5_control.feasibility_table(a5cfg, a.datasets, a.splits_dir, log)
            n_warm = tab.height * len(a5cfg["settings"])
            n_cold = int((tab["cold_arm"] == "train").sum()) * len(a5cfg["settings"])
            log.info("A5: %d WARM runs + %d matched-COLD runs "
                     "(FULL and reused-COLD arms are free re-analyses)",
                     n_warm, n_cold)
            total += n_warm + n_cold
        except Exception as exc:
            log.warning("A5 plan unavailable (%r); design 8.2.5 expects 48 WARM + 16 "
                        "matched-COLD runs", exc)
        log.info("R6: 2 settings x %d datasets = %d runs", len(a.datasets),
                 2 * len(a.datasets))
        total += 2 * len(a.datasets)
        log.info("TOTAL planned runs (GPU + CPU): %d; design 9.2 after revision 2 "
                 "budgets 202 GPU runs ~ 25.4 GPU h + ~19.5 CPU h concurrent", total)
        return 0

    git = utils.require_clean_repo(a.allow_dirty)      # design 9.6, once per batch
    log.info("git commit %s (dirty=%s)", git["commit7"], git["dirty"])

    if "preflight" in a.blocks:
        import subprocess

        # split manifests: read-only, checksum-verified, never regenerated
        rep = datamod.verify_manifest_checksums(a.splits_dir)
        log.info("split manifests verified against MANIFEST.sha256: %d files, all_ok=%s",
                 rep["n_files_checked"], rep["all_ok"])
        write_json(repo_path("results") / "manifest_verification.json", rep)

        log.info("preflight: unit tests")
        tests_dir = Path(__file__).resolve().parent.parent / "tests"
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(tests_dir)],
                           capture_output=True, text=True)
        if r.returncode != 0 and "No module named pytest" in (r.stderr or ""):
            r = subprocess.run([sys.executable, str(tests_dir / "run_checks.py")],
                               capture_output=True, text=True)
        log.info(r.stdout[-4000:] or r.stderr[-4000:])
        if r.returncode != 0:
            raise SystemExit("ABORT: unit tests failed -- fix before running the grid")
        for ds in a.datasets:
            datamod.load_bundle(ds, a.processed_dir)
        log.info("preflight OK")

    if "noise" in a.blocks:
        import noise_ceiling

        noise_ceiling.main(["--datasets", *a.datasets]
                           + (["--splits-dir", str(a.splits_dir)] if a.splits_dir else []))

    if "hpo" in a.blocks:
        import tune

        tune.main(["--datasets", *a.datasets, "--regimes", *a.regimes]
                  + (["--quick"] if a.quick else [])
                  + (["--allow-dirty"] if a.allow_dirty else [])
                  + (["--splits-dir", str(a.splits_dir)] if a.splits_dir else []))

    sel = repo_path("results") / "hpo_selected.json"
    hpo = utils.read_json(sel) if sel.is_file() else None
    if hpo is None:
        log.warning("results/hpo_selected.json missing -- runs will use the published "
                    "default hyperparameters. Acceptable for a smoke test ONLY.")

    if "cheap" in a.blocks:
        run_cells(plan_main_grid(a.datasets, CHEAP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root)
    if "davis_deep" in a.blocks and "davis" in a.datasets:
        run_cells(plan_main_grid(["davis"], DEEP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root)
    if "kiba_deep" in a.blocks and "kiba" in a.datasets:
        run_cells(plan_main_grid(["kiba"], DEEP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root)

    if "a5_manifests" in a.blocks:
        import a5_control

        a5cfg = a5_control.load_a5_config()
        sdir = Path(a.splits_dir or repo_path("splits"))
        if (sdir / f"{a.datasets[0]}_a5-C1_k{a5cfg['n_folds']}.json").is_file():
            log.info("A5 manifests already present -- NOT rebuilt (design 4.4)")
        else:
            a5_control.build_all(a5cfg, a.datasets, a.splits_dir, log)

    if "a5" in a.blocks:
        import a5_control

        a5cfg = a5_control.load_a5_config()
        a5_control.run_block(a5cfg, a.datasets, a.quick, a.allow_dirty, hpo,
                             a.splits_dir, a.processed_dir, a.run_root)
        a5_control.decompose(a5cfg, a.datasets, a.run_root, a.splits_dir)

    if "r6" in a.blocks:
        import calibrate_r6

        calibrate_r6.main(["--datasets", *a.datasets]
                          + (["--quick"] if a.quick else [])
                          + (["--allow-dirty"] if a.allow_dirty else []))

    if "aggregate" in a.blocks:
        agg.main(["--run-root", str(a.run_root)] if a.run_root else [])

    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(repo_path("results") / "run_all_status.json", status)
    log.info("done: %d completed, %d skipped, %d failed",
             len(status["completed"]), len(status["skipped"]), len(status["failed"]))
    return 1 if status["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
