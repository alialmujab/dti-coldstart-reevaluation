"""
calibrate_asha.py -- measure what ASHA actually saves, on ONE real HPO cell.

design.md revision 4 § 6.4 introduces an ASHA pruner and raises the trial allowance to
the final-run budget. The GPU-hour consequence of that change cannot be estimated from
the document: it depends on how many trials the pruner kills and when. § 12 step 5b
therefore asks for **one** full HPO cell under the § 6.4 rules, and the coordinator
asks for the measured saving before any budget is approved.

This script runs that single cell through `tune.tune_cell` (so the measurement uses the
production code path, pruner included) and writes `results/hpo_asha_calibration.json`:

    epochs_consumed_measured          summed over all trials of this invocation
    epochs_if_no_pruning_upper_bound  n_trials x max_epochs (the full allowance)
    measured_epoch_fraction_vs_unpruned   the first divided by the second
    per_trial                         state + the last reported step of every trial

`measured_epoch_fraction_vs_unpruned` is deliberately named against the **allowance**,
not against a counterfactual nobody can observe: without pruning every trial is
*allowed* 150 epochs, and early stopping would still have ended some of them sooner,
so the fraction is an upper bound on the saving and a lower bound on the cost. That
asymmetry is stated in the file.

CLI (the default cell is the worst-behaved one that has been measured):
    python calibrate_asha.py
    python calibrate_asha.py --dataset kiba --regime coldtarget --setting M2_graphdta
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import utils
from utils import CFG, repo_path, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Measure the ASHA saving (design 12/5b).")
    ap.add_argument("--dataset", default="kiba")
    ap.add_argument("--regime", default="coldtarget")
    ap.add_argument("--setting", default="M2_graphdta")
    ap.add_argument("--hpo-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-run", action="store_true",
                    help="do not optimise: re-derive the accounting from the existing "
                         "study.db + selected.json (reproducible after a crash, and "
                         "the only correct way to re-report a finished cell)")
    ap.add_argument("--mark-orphans-failed", action="store_true",
                    help="set any trial left RUNNING by a killed process to FAIL so "
                         "the study is consistent; the trial and its consumed epochs "
                         "stay in the record")
    ap.add_argument("--wall-hours", type=float, default=None,
                    help="with --no-run: the wall time of the original invocation, if "
                         "it is known from the earlier report")
    a = ap.parse_args(argv)

    import optuna

    import tune

    log = utils.get_logger("calibrate_asha")
    if a.no_run:
        cell = f"{a.dataset}_{a.regime}_{a.setting}"
        sel = (a.hpo_root or (repo_path("runs") / "hpo")) / cell / "selected.json"
        if not sel.is_file():
            raise SystemExit(f"ABORT: {sel} missing -- nothing to re-derive")
        res = utils.read_json(sel)
        wall = (a.wall_hours or 0.0) * 3600.0
    else:
        t0 = time.perf_counter()
        res = tune.tune_cell(a.dataset, a.regime, a.setting, quick=False,
                             hpo_root=a.hpo_root)
        wall = time.perf_counter() - t0

    storage = res["storage"]
    study = optuna.load_study(study_name=res["cell"], storage=storage)

    # a process killed mid-trial (two power cuts during this calibration) leaves a
    # trial in RUNNING state. Its epochs were really spent but Optuna will never
    # record a value for it, so it is accounted separately and never silently dropped.
    orphans = [t for t in study.trials
               if t.state == optuna.trial.TrialState.RUNNING]
    if orphans and a.mark_orphans_failed:
        for t in orphans:
            study._storage.set_trial_state_values(
                t._trial_id, optuna.trial.TrialState.FAIL)
            log.warning("marked orphan trial %d (last step %s) as FAIL; its epochs "
                        "stay in the record", t.number,
                        max(t.intermediate_values) if t.intermediate_values else None)
        study = optuna.load_study(study_name=res["cell"], storage=storage)

    per_trial, counted_epochs, orphan_epochs = [], 0, 0
    for t in study.trials:
        steps = sorted(t.intermediate_values) if t.intermediate_values else []
        last = steps[-1] if steps else None
        per_trial.append({"number": t.number, "state": str(t.state),
                          "last_step": last, "value": t.value})
        if t.state in (optuna.trial.TrialState.COMPLETE,
                       optuna.trial.TrialState.PRUNED):
            counted_epochs += int(last or 0)
        elif last:
            orphan_epochs += int(last)

    b = int(CFG["tuning"]["n_trials"])
    max_ep = int(res["max_epochs_per_trial"])
    # derived from the study (reproducible from the committed db), not from an
    # in-memory counter that a crash can lose
    consumed = counted_epochs
    upper = b * max_ep
    report = {
        "design_ref": "design.md 6.4 (ASHA), 12 step 5b",
        "generated": utils.env_report()["timestamp"],
        "git_commit": utils.git_commit(),
        "cell": res["cell"],
        "wall_seconds": round(wall, 1),
        "wall_hours": round(wall / 3600.0, 3),
        "n_trials_target": b,
        "n_trials_complete": res["n_trials_complete"],
        "n_trials_pruned": res["n_trials_pruned"],
        "n_trials_failed": res["n_trials_failed"],
        "n_trials_spent_complete_plus_pruned": res.get("n_trials_spent"),
        "budget_equal": res.get("budget_equal"),
        "budget_equal_definition": res.get("budget_equal_definition"),
        "max_epochs_per_trial": max_ep,
        "patience": res["patience"],
        "min_epochs_before_early_stop": res["min_epochs_before_early_stop"],
        "pruner": res["pruner"],
        "epochs_consumed_measured": consumed,
        "epochs_consumed_derivation": "sum of the last reported epoch over the COMPLETE "
                                      "and PRUNED trials, read from study.db",
        "epochs_if_no_pruning_upper_bound": upper,
        "measured_epoch_fraction_vs_unpruned": (round(consumed / upper, 4)
                                                if upper else None),
        # the orphan accounting: epochs that were really spent but belong to no
        # counted trial, so the fraction above UNDERSTATES the true cost
        "n_orphan_trials": len(orphans),
        "orphan_epochs_not_counted": orphan_epochs,
        "epochs_consumed_including_orphans": consumed + orphan_epochs,
        "measured_epoch_fraction_including_orphans": (
            round((consumed + orphan_epochs) / upper, 4) if upper else None),
        "orphan_note": (
            "a power cut killed an earlier invocation mid-trial, leaving trial(s) in "
            "RUNNING state. Their epochs were really spent on the GPU but Optuna "
            "never recorded a value for them, so `epochs_consumed_measured` excludes "
            "them and therefore UNDERSTATES the true cost by "
            f"{orphan_epochs} epoch(s). `*_including_orphans` is the conservative "
            "figure. The orphan trials are kept in `per_trial` as the audit trail; "
            "--mark-orphans-failed only fixes their state so the study is consistent."
            if orphans or orphan_epochs else "no orphan trials in this study"),
        "seconds_per_epoch_implied": (round(wall / consumed, 3) if consumed else None),
        "best_value_val_mse": res["best_value_val_mse"],
        "best_params": res["best_params"],
        "per_trial": per_trial,
        "interpretation": [
            "the fraction is measured against the full ALLOWANCE (12 x 150 epochs); "
            "without pruning, early stopping would still have ended some trials "
            "sooner, so the fraction is an upper bound on the saving and the implied "
            "budget is an upper bound on the cost",
            "one cell only -- the worst-behaved cell measured so far; other cells may "
            "prune more or less, and this file says which cell it was",
        ],
    }
    out = a.out or (repo_path("results") / "hpo_asha_calibration.json")
    write_json(out, report)
    log.info("cell %s: %d epochs consumed of a %d-epoch allowance (%.1f %%), "
             "%d pruned / %d complete, wall %.2f h -> %s",
             res["cell"], consumed, upper, 100.0 * consumed / max(upper, 1),
             res["n_trials_pruned"], res["n_trials_complete"], wall / 3600.0, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
