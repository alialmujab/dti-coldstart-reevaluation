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
    a = ap.parse_args(argv)

    import optuna

    import tune

    log = utils.get_logger("calibrate_asha")
    t0 = time.perf_counter()
    res = tune.tune_cell(a.dataset, a.regime, a.setting, quick=False,
                         hpo_root=a.hpo_root)
    wall = time.perf_counter() - t0

    storage = res["storage"]
    study = optuna.load_study(study_name=res["cell"], storage=storage)
    per_trial = []
    for t in study.trials:
        steps = sorted(t.intermediate_values) if t.intermediate_values else []
        per_trial.append({"number": t.number, "state": str(t.state),
                          "last_step": (steps[-1] if steps else None),
                          "value": t.value})
    b = int(CFG["tuning"]["n_trials"])
    max_ep = int(res["max_epochs_per_trial"])
    consumed = int(res["epochs_consumed_this_invocation"])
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
        "max_epochs_per_trial": max_ep,
        "patience": res["patience"],
        "min_epochs_before_early_stop": res["min_epochs_before_early_stop"],
        "pruner": res["pruner"],
        "epochs_consumed_measured": consumed,
        "epochs_if_no_pruning_upper_bound": upper,
        "measured_epoch_fraction_vs_unpruned": (round(consumed / upper, 4)
                                                if upper else None),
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
