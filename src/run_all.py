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
  A5         48 WARM runs (4 settings x 2 datasets x 2 controls x 3 folds) + 24
             matched-COLD runs (all 6 Davis fold-cells x 4 settings, design 8.2.5
             revision 3); `a5_control.py --dry-run` derives both numbers from the
             manifests rather than trusting this comment
  R6         2 settings x 2 datasets                        =   4 GPU runs
i.e. 202 GPU runs, about 25.4 GPU hours (design 9.2 after revision 3), with roughly
19.5 CPU hours of forests running concurrently.

Hyperparameters are never improvised: `resolve_params` ABORTS when a cell has no
`results/hpo_selected.json` entry, when that entry was produced in `--quick` mode, or
when its `budget_equal` is false (design 6; audit C3). `--allow-untuned` exists only
for deliberately throw-away grids and stamps `params_source="default"` into every run.

Parallelism: `--parallel N` runs N cells as separate processes. Shared artefacts (graph
cache, ECFP/AAC caches) are built once before the fan-out and are additionally
file-locked; every run records `parallel.workers` in its config.json because with
`cudnn.benchmark=True` results are not bit-wise reproducible. The default comes from
`config.yaml runtime.max_parallel_runs`, which is **1**: on a measured 35-run slice of
the cheap block two workers were 10 % SLOWER (229.5 s vs 208.1 s wall), because these
cells are dominated by per-process setup rather than GPU work and one process already
reaches 73 % GPU utilisation (results/parallel_speedup_measurement.json).

CLI:
    python run_all.py --dry-run                   # print the plan, run nothing
    python run_all.py --blocks preflight cheap    # one block at a time
    python run_all.py --parallel 3                # concurrency from the CLI
    python run_all.py                             # everything, resumable
"""

from __future__ import annotations

import argparse
import json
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

# Blocks that write a file Git TRACKS, so running them makes the working tree dirty.
# `noise`  -> results/noise_ceiling.json       (a fixed reference measurement)
# `a5_manifests` -> data/splits/*_a5-C*_k3.json + MANIFEST.sha256 (split artefacts)
TRACKED_ARTEFACT_BLOCKS = {"noise", "a5_manifests"}
# Blocks that train, i.e. whose every run re-checks the design 9.6 git gate.
TRAINING_BLOCKS = {"hpo", "cheap", "davis_deep", "kiba_deep", "a5", "r6"}


def plan_main_grid(datasets, settings, regimes, splits_dir=None) -> list[tuple]:
    """Enumerate cells from the FOLD IDS PRESENT IN THE MANIFESTS (zero-based)."""
    cells = []
    for ds in datasets:
        for regime in regimes:
            for fold in datamod.fold_ids(ds, regime, splits_dir):
                for setting in settings:
                    cells.append((ds, regime, fold, setting))
    return cells


def resolve_params(ds, regime, setting, hpo, allow_untuned: bool,
                   allow_failed_trials: bool = False
                   ) -> tuple[dict | None, str, dict]:
    """design 6 / audit C3: a missing or short HPO cell ABORTS. There is no silent
    default path, because a grid in which some settings are tuned over 12 Optuna
    trials and others sit at the published centre of the search space is unpublishable
    and indistinguishable from a tuned one after the fact.

    Returns `(params, params_source, hpo_meta)`.

    re-audit RC-2: `--allow-untuned` must NOT launder a degraded selection. A short or
    quick study is labelled `hpo_short` / `hpo_quick`, never `hpo`, and the degree of
    the violation (`n_trials_complete` / `n_trials_target` / `budget_equal`) travels
    into `config.json`, `metrics.json` and the aggregated table. Otherwise the one
    escape hatch that matters erases its own trace and the paper would claim the § 6
    equal-budget guarantee while violating it, with no field dissenting.
    """
    if setting in NO_HPO:
        # Z1/Z2 have no hyperparameters at all; aggregate.NO_HPO_SETTINGS exempts them
        # from the provenance comparison (re-audit RC-1)
        return None, "default", {"reason": "setting has no hyperparameters"}
    cell = f"{ds}_{regime}_{setting}"
    if hpo is None or cell not in hpo:
        if allow_untuned:
            return None, "default", {"cell": cell, "reason": "no HPO entry",
                                     "allow_untuned": True}
        raise SystemExit(
            f"ABORT: no HPO entry for {cell}. design 6 requires an equal tuning "
            "budget for every setting; running some cells tuned and others on the "
            "published defaults invalidates the whole comparison.\n"
            "Run `python src/tune.py` first, or pass --allow-untuned if you are "
            "deliberately producing a throw-away grid.")
    entry = hpo[cell]
    meta = {"cell": cell,
            "n_trials_complete": entry.get("n_trials_complete"),
            "n_trials_spent": entry.get("n_trials_spent"),
            "n_trials_pruned": entry.get("n_trials_pruned"),
            "n_trials_target": entry.get("n_trials_target"),
            "budget_equal": entry.get("budget_equal"),
            "quick_mode": bool(entry.get("quick_mode")),
            "best_value_val_mse": entry.get("best_value_val_mse")}
    if entry.get("quick_mode"):
        if not allow_untuned:
            raise SystemExit(f"ABORT: HPO cell {cell} was tuned in --quick mode; its "
                             "best_params are not a real selection.")
        meta["degraded"] = "quick_mode"
        return entry["best_params"], "hpo_quick", meta
    if entry.get("budget_equal") is False:
        if not allow_untuned:
            raise SystemExit(
                f"ABORT: HPO cell {cell} completed {entry.get('n_trials_complete')} of "
                f"{entry.get('n_trials_target')} trials (budget_equal=false). "
                "design 6: the decisive condition is not how many trials but that "
                "they are EQUAL.")
        meta["degraded"] = "short_budget"
        return entry["best_params"], "hpo_short", meta
    # audit A3-M5 / A4-M2: `n_trials_failed` was written and never read. Trial failures
    # are NOT random -- the large configurations are the ones that exhaust memory -- so
    # a cell with failures has a TRUNCATED search space while reporting an equal
    # budget. But zero tolerance is wrong too: with 504 trials one transient failure is
    # near-certain, and aborting on it would stop the grid on its first block. The
    # threshold is DECLARED IN ADVANCE in config.yaml, and its own escape hatch is a
    # SEPARATE flag, so tolerating one flake in one cell cannot silently also permit a
    # missing / short / quick study in the other 41 cells (that conflation is the
    # defect RC-2 was about).
    n_failed = int(entry.get("n_trials_failed") or 0)
    if n_failed:
        limit = int(CFG["tuning"].get("max_failed_trials_per_cell", 0))
        meta["n_trials_failed"] = n_failed
        meta["max_failed_trials_per_cell"] = limit
        meta["degraded"] = "failed_trials"
        if n_failed > limit and not allow_failed_trials:
            raise SystemExit(
                f"ABORT: HPO cell {cell} has {n_failed} FAILED trial(s), above the "
                f"declared tuning.max_failed_trials_per_cell = {limit}. Failures are "
                "not random (the high-capacity configurations are the ones that run "
                "out of memory), so this cell explored a truncated search space while "
                "its trial count looks equal. Investigate "
                "runs/hpo/<cell>/hpo.log, fix or shrink the offending configuration "
                "and re-run the cell; or pass --allow-failed-trials to accept it "
                "explicitly. That flag is deliberately NOT --allow-untuned: it does "
                "not permit a missing, short or quick study anywhere.")
        if n_failed > limit:
            meta["above_declared_threshold"] = True
        # the tag is kept in EVERY case, including within the threshold, so the cell is
        # visible in aggregate.check_table_integrity rather than looking pristine
        return entry["best_params"], "hpo_failed_trials", meta
    return entry["best_params"], "hpo", meta


def _train_subprocess(payload: dict) -> dict:
    """Run one cell in its own process (used when --parallel > 1)."""
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve().parent / "train.py"),
           "--dataset", payload["ds"], "--regime", payload["regime"],
           "--fold", str(payload["fold"]), "--setting", payload["setting"],
           "--params-source", payload["params_source"],
           # NOTE: this is the CONFIGURED fan-out, not the number of runs actually
           # co-resident at this child's moment (re-audit RM-10 item 2).
           "--parallel-workers", str(payload["workers"])]
    if payload["params"] is not None:
        cmd += ["--params-json", json.dumps(payload["params"])]
    if payload.get("hpo_meta"):
        cmd += ["--hpo-meta-json", json.dumps(payload["hpo_meta"])]
    for flag, key in (("--quick", "quick"), ("--allow-dirty", "allow_dirty")):
        if payload.get(key):
            cmd.append(flag)
    for opt, key in (("--arm", "arm"), ("--run-root", "run_root"),
                     ("--splits-dir", "splits_dir"), ("--processed-dir", "processed_dir")):
        if payload.get(key):
            cmd += [opt, str(payload[key])]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": r.returncode, "seconds": round(time.perf_counter() - t0, 1),
            "stdout_tail": (r.stdout or "")[-1500:], "stderr_tail": (r.stderr or "")[-1500:]}


def run_cells(cells, hpo, quick, allow_dirty, status, log, splits_dir=None,
              processed_dir=None, run_root=None, allow_untuned=False, parallel=1,
              allow_failed_trials=False, allow_mixed_commits=False):
    import train as trainmod

    done = agg.completed_cells(run_root)
    head = utils.git_commit()
    todo = []
    for (ds, regime, fold, setting) in cells:
        key = (ds, regime, fold, setting, None)      # main-grid runs have no arm
        params, src, meta = resolve_params(ds, regime, setting, hpo,
                                           allow_untuned, allow_failed_trials)
        # re-audit RM-1: the provenance arguments were omitted at this call site, so
        # the check degenerated to `key in done`. They are passed now, which is the
        # whole point of the provenance-aware resume index.
        resolved = params if params is not None else trainmod.default_params(setting)
        if agg.cell_is_done(done, key, git_commit=head,
                            manifest_sha256=datamod.manifest_sha256(ds, regime,
                                                                    splits_dir),
                            params_hash=agg.params_hash(resolved),
                            ignore_commit=allow_mixed_commits) and not quick:
            log.info("skip (done): %s", key)
            status["skipped"].append(list(key))
            continue
        todo.append((key, params, src, meta))

    if parallel > 1 and todo:
        # Shared artefacts are built ONCE, before fanning out: the molecular-graph
        # cache is a hard requirement (design 9.3-4) and two processes writing it
        # would corrupt it. The per-file locks in data.py are the second line.
        # (`datamod` is imported at module level -- a local `import data as datamod`
        # here would shadow it for the WHOLE function and break the resume key.)
        for ds in sorted({k[0] for k, _, _, _ in todo}):
            if any(k[3] == "M2_graphdta" for k, _, _, _ in todo if k[0] == ds):
                log.info("prebuilding the graph cache for %s before parallel fan-out", ds)
                datamod.build_graph_cache(datamod.load_bundle(ds, processed_dir), log=log)
            datamod.ecfp_matrix(datamod.load_bundle(ds, processed_dir))
            datamod.aac_matrix(datamod.load_bundle(ds, processed_dir))
        from concurrent.futures import ThreadPoolExecutor

        log.info("running %d cells with %d concurrent worker processes", len(todo),
                 parallel)
        payloads = [{"ds": k[0], "regime": k[1], "fold": k[2], "setting": k[3],
                     "arm": k[4], "params": p, "params_source": s, "hpo_meta": m,
                     "quick": quick,
                     "allow_dirty": allow_dirty, "run_root": run_root,
                     "splits_dir": splits_dir, "processed_dir": processed_dir,
                     "workers": parallel}
                    for (k, p, s, m) in todo]
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            for (k, _, _, _), res in zip(todo, pool.map(_train_subprocess, payloads)):
                if res["returncode"] == 0:
                    status["completed"].append({"cell": list(k), "seconds": res["seconds"],
                                                "parallel": parallel})
                else:
                    log.error("FAILED %s (rc=%s): %s", k, res["returncode"],
                              res["stderr_tail"] or res["stdout_tail"])
                    status["failed"].append({"cell": list(k), "error": res["stderr_tail"],
                                             "stdout": res["stdout_tail"]})
                write_json(repo_path("results") / "run_all_status.json", status)
        return

    for (key, params, src, meta) in todo:
        ds, regime, fold, setting, _ = key
        t0 = time.perf_counter()
        try:
            res = trainmod.run_one(ds, regime, fold, setting, params=params,
                                   quick=quick, allow_dirty=allow_dirty,
                                   run_root=run_root, splits_dir=splits_dir,
                                   processed_dir=processed_dir, params_source=src,
                                   parallel_workers=1, hpo_meta=meta)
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
    ap.add_argument("--progress", action="store_true",
                    help="print how many cells of each block are finished and exit; "
                         "safe to run at any time, including while a batch is running")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--allow-failed-trials", action="store_true",
                    help="accept HPO cells with MORE failed trials than "
                         "tuning.max_failed_trials_per_cell. Deliberately separate "
                         "from --allow-untuned: it permits nothing else (audit A4-M2)")
    ap.add_argument("--allow-untuned", action="store_true",
                    help="DELIBERATE throw-away grid: skip the design 6 HPO gate")
    ap.add_argument("--allow-mixed-commits", action="store_true",
                    help="permit resuming into runs made at a different commit")
    ap.add_argument("--parallel", type=int,
                    default=int(CFG["runtime"].get("max_parallel_runs", 1)),
                    help="concurrent worker processes (config.yaml "
                         "runtime.max_parallel_runs; conservative default 2)")
    a = ap.parse_args(argv)

    log = utils.get_logger("run_all", repo_path("runs") / "run_all.log")
    status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "blocks": a.blocks,
              "parallel": a.parallel, "allow_untuned": a.allow_untuned,
              "completed": [], "failed": [], "skipped": []}

    if a.progress:
        # Read-only: counts finished cells from runs/ against the planned grid. Safe to
        # run while a batch is in flight (it only globs metrics.json).
        done = agg.completed_cells(a.run_root)
        done_keys = set(done)
        lines, tot_done, tot_plan = [], 0, 0
        for name, settings in (("cheap", CHEAP), ("davis_deep", DEEP),
                               ("kiba_deep", DEEP)):
            dss = (a.datasets if name == "cheap"
                   else (["davis"] if name == "davis_deep" else ["kiba"]))
            cells = plan_main_grid(dss, settings, a.regimes, a.splits_dir)
            n_done = sum(1 for (ds, rg, f, s) in cells
                         if (ds, rg, f, s, None) in done_keys)
            lines.append((name, n_done, len(cells)))
            tot_done += n_done
            tot_plan += len(cells)
        # A5: WARM everywhere + the matched-COLD arms the manifests ask for
        try:
            import a5_control

            a5cfg = a5_control.load_a5_config()
            a5_settings = [a5cfg["settings_map"][s] for s in a5cfg["settings"]]
            n_done = n_plan = 0
            for ds in a.datasets:
                for control in a5cfg["controls"]:
                    man = datamod.read_manifest(ds, f"a5-{control}", a.splits_dir)
                    for fe in man["folds"]:
                        arms = ["warm"] + (["cold"] if fe["arms"]["cold"]["source"]
                                           == "train" else [])
                        for arm in arms:
                            for s in a5_settings:
                                n_plan += 1
                                if (ds, f"a5-{control}", int(fe["fold"]), s,
                                        arm) in done_keys:
                                    n_done += 1
            lines.append(("a5", n_done, n_plan))
            tot_done += n_done
            tot_plan += n_plan
        except Exception as exc:
            lines.append((f"a5 (unavailable: {exc!r})", 0, 0))
        # HPO cells
        sel = repo_path("results") / "hpo_selected.json"
        hpo_done = len(utils.read_json(sel)) if sel.is_file() else 0
        hpo_plan = len(a.datasets) * len(a.regimes) * 7
        for name, nd, np_ in lines:
            log.info("%-11s %4d / %-4d finished", name, nd, np_)
        log.info("%-11s %4d / %-4d cells tuned (B = %s from config.yaml)", "hpo",
                 hpo_done, hpo_plan, CFG["tuning"]["n_trials"])
        log.info("%-11s %4d / %-4d training runs finished (%.1f %%)", "TOTAL",
                 tot_done, tot_plan, 100.0 * tot_done / max(tot_plan, 1))
        st = repo_path("results") / "run_all_status.json"
        if st.is_file():
            s = utils.read_json(st)
            log.info("last batch: started %s, %d completed / %d failed / %d skipped",
                     s.get("started"), len(s.get("completed", [])),
                     len(s.get("failed", [])), len(s.get("skipped", [])))
        return 0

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
        log.info("TOTAL planned runs (GPU + CPU): %d", total)
        bud = repo_path("results") / "budget_estimate.json"
        if bud.is_file():
            b = utils.read_json(bud)
            log.info("MEASURED budget (results/budget_estimate.json, from "
                     "results/time_calibration.json): %.2f GPU h + %.2f CPU h; "
                     "per block: %s", b["total_gpu_hours_measured_part"],
                     b["total_cpu_hours_measured_part"],
                     {k: v.get("gpu_hours_measured_part")
                      for k, v in b["blocks"].items()})
            if b["cells_without_a_measured_rate"]:
                log.warning("%d cell group(s) still have no measured rate and are "
                            "EXCLUDED from that total",
                            len(b["cells_without_a_measured_rate"]))
        else:
            log.warning("no measured budget yet: run `python src/calibrate_time.py` "
                        "then `python src/budget_estimate.py` (design 9.0.3 gate)")
        log.info("concurrency: %d worker process(es) (config.yaml "
                 "runtime.max_parallel_runs)", a.parallel)
        return 0

    # A block that writes a TRACKED file cannot share a command with a training block:
    # it dirties the tree, and then the design 9.6 gate -- which every single run
    # re-checks -- stops the batch. Refusing the combination explicitly is preferable
    # to committing from inside the runner: an automatic commit would create a code
    # version the researcher never reviewed, which is the opposite of what the gate is
    # for. The two commands are printed instead.
    producers = sorted(TRACKED_ARTEFACT_BLOCKS.intersection(a.blocks))
    trainers = sorted(TRAINING_BLOCKS.intersection(a.blocks))
    if producers and trainers:
        rest = [b for b in a.blocks if b not in producers]
        raise SystemExit(
            f"ABORT: blocks {producers} write files that Git tracks "
            "(results/noise_ceiling.json, data/splits/*_a5-C*_k3.json + "
            "MANIFEST.sha256), so they would leave the tree dirty and the design 9.6 "
            f"gate would then stop the training blocks {trainers} -- possibly hours "
            "in. Run them as two commands and commit in between:\n\n"
            f"  python src/run_all.py --blocks {' '.join(producers)}\n"
            '  git add -A && git commit -m "regenerate <artefact>"\n'
            f"  python src/run_all.py --blocks {' '.join(rest)}\n\n"
            "If those artefacts are already up to date (the usual case), simply drop "
            f"{producers} from the command.")

    git = utils.require_clean_repo(a.allow_dirty)      # design 9.6, once per batch
    log.info("git commit %s (dirty=%s)", git["commit7"], git["dirty"])

    # audit MAJOR-2: a 4-5 day batch must not silently mix two code generations
    prov = agg.run_provenance(a.run_root)
    other = sorted(c for c in prov["commits"] if c and c != git["commit"])
    if other and not a.allow_mixed_commits:
        raise SystemExit(
            "ABORT: runs/ already contains runs from other commit(s) "
            f"{[c[:7] for c in other]} while HEAD is {git['commit7']}. Resuming would "
            "mix code generations inside one grid with nothing in main_table.csv to "
            "show it. Either re-run those cells at HEAD, archive runs/, or pass "
            "--allow-mixed-commits deliberately.")
    if other:
        log.warning("resuming across commits %s (--allow-mixed-commits)",
                    [c[:7] for c in other])

    if "preflight" in a.blocks:
        import subprocess

        # split manifests: read-only, checksum-verified, never regenerated
        rep = datamod.verify_manifest_checksums(a.splits_dir)
        log.info("split manifests verified against MANIFEST.sha256: %d files, all_ok=%s",
                 rep["n_files_checked"], rep["all_ok"])
        # the processed parquets + similarity matrices every manifest indexes into
        prep = datamod.verify_processed_checksums(a.processed_dir)
        log.info("processed data verified: %d files, all_ok=%s",
                 prep["n_files_checked"], prep["all_ok"])
        write_json(repo_path("results") / "manifest_verification.json",
                   {"splits": rep, "processed": prep})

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
    train_blocks = [b for b in ("cheap", "davis_deep", "kiba_deep", "a5") if b in a.blocks]
    if hpo is None and train_blocks and not a.allow_untuned:
        raise SystemExit(
            "ABORT: results/hpo_selected.json does not exist, so no cell can be "
            f"trained with a tuned configuration, yet blocks {train_blocks} were "
            "requested. design 6 requires an equal tuning budget for every setting "
            "(see resolve_params). Run `--blocks hpo` first, or pass --allow-untuned "
            "for a deliberately throw-away grid.")

    kw = dict(allow_untuned=a.allow_untuned, parallel=a.parallel,
              allow_failed_trials=a.allow_failed_trials,
              allow_mixed_commits=a.allow_mixed_commits)
    if "cheap" in a.blocks:
        run_cells(plan_main_grid(a.datasets, CHEAP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root, **kw)
    if "davis_deep" in a.blocks and "davis" in a.datasets:
        run_cells(plan_main_grid(["davis"], DEEP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root, **kw)
    if "kiba_deep" in a.blocks and "kiba" in a.datasets:
        run_cells(plan_main_grid(["kiba"], DEEP, a.regimes, a.splits_dir),
                  hpo, a.quick, a.allow_dirty, status, log, a.splits_dir,
                  a.processed_dir, a.run_root, **kw)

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
                             a.splits_dir, a.processed_dir, a.run_root,
                             allow_untuned=a.allow_untuned, parallel=a.parallel,
                             allow_failed_trials=a.allow_failed_trials,
                             allow_mixed_commits=a.allow_mixed_commits)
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
