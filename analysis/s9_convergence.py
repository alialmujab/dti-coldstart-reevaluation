"""Stage 9 -- the convergence/epoch-floor census (audit 5 item C2 last paragraph and
item g of the re-analysis brief) and the data for the locked convergence figure.

Why this stage exists: the previous report said "not one fold is flagged
`best_epoch_is_first_while_training_loss_still_falling`, so the design 6.5 epoch floor is
not manufacturing collapse out of unconverged optimisation". That is true *about the
flag* and over-reads it. The flag fires only at `best_epoch == 1`; this stage measures
the quantities the flag does not cover, per run, from `per_fold.csv` and each run's own
`train_log.csv`:

  * how many trained runs stopped exactly at the design 6.5 30-epoch floor,
  * how many selected a checkpoint in the first five epochs with the training loss still
    falling, named run by run,
  * how many stopped with `train_mse_still_falling = true` at all.

It also quantifies the influence of the one degenerate fold that survived the
`kiba/colddrug M1_deepdta` re-run (fold 4, best_epoch 3 of 30). The leave-fold-out mean
is computed as a DIAGNOSTIC and labelled as one: design 8.4.1 G5 forbids publishing a
mean over folds selected on an outcome-correlated criterion, so it is never an
alternative published mean.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
pf = C.per_fold()
pl = C.pl

EPOCH_FLOOR = 30          # design 6.5 min_epochs_before_early_stop
EARLY = 5                 # "a checkpoint in the first five epochs"


def run_dir(rd: str) -> Path:
    p = Path(rd)
    if not p.is_absolute():
        p = C.EXP / rd
    if not (p / "train_log.csv").is_file():
        p = C.RUNS / Path(rd).name
    return p


trained = pf.filter(pl.col("epochs_run").is_not_null())
rows = []
for r in trained.iter_rows(named=True):
    d = run_dir(r["run_dir"])
    tl = pl.read_csv(d / "train_log.csv") if (d / "train_log.csv").is_file() else None
    rows.append({
        "run_id": r["run_id"], "dataset": r["dataset"], "regime": r["regime"],
        "arm": r["arm"], "setting": r["setting"], "fold": r["fold"],
        "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
        "train_mse_still_falling": bool(r["train_mse_still_falling"]),
        "best_epoch_is_first": bool(r["best_epoch_is_first"]),
        "stopped_at_epoch_floor": int(r["epochs_run"]) == EPOCH_FLOOR,
        "best_epoch_le_5": int(r["best_epoch"]) <= EARLY,
        "val_mse": r["val_mse"], "mse": r["mse"],
        "train_mse_first": None if tl is None else float(tl["train_mse"][0]),
        "train_mse_last": None if tl is None else float(tl["train_mse"][-1]),
        "val_mse_at_best": (None if tl is None else
                            float(tl["val_mse"][int(r["best_epoch"]) - 1])),
        "val_mse_last": None if tl is None else float(tl["val_mse"][-1]),
        "train_log": str(d / "train_log.csv"),
    })

n_tr = len(rows)
floor_runs = [r for r in rows if r["stopped_at_epoch_floor"]]
early_runs = [r for r in rows if r["best_epoch_le_5"] and r["train_mse_still_falling"]]
falling = [r for r in rows if r["train_mse_still_falling"]]
first = [r for r in rows if r["best_epoch_is_first"]]

# the five superseded runs, read from the preserved archive, so the change in the census
# relative to audit 5 is measured rather than asserted
ARCH = C.EXP.parent / "rerun-archive-kiba-colddrug-M1-deepdta" / "runs"
arch = []
if ARCH.is_dir():
    for d in sorted(ARCH.iterdir()):
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cost"]
        arch.append({"run_id": d.name, "best_epoch": m["best_epoch"],
                     "epochs_run": m["epochs_run"],
                     "train_mse_still_falling": bool(m["train_mse_still_falling"]),
                     "stopped_at_epoch_floor": int(m["epochs_run"]) == EPOCH_FLOOR,
                     "best_epoch_le_5": int(m["best_epoch"]) <= EARLY})

census = {
    "n_trained_runs": n_tr,
    "n_best_epoch_le_5_any": sum(1 for r in rows if r["best_epoch_le_5"]),
    "superseded_runs_archive": arch,
    "superseded_contribution": {
        "n_stopped_at_floor": sum(1 for r in arch if r["stopped_at_epoch_floor"]),
        "n_best_epoch_le_5": sum(1 for r in arch if r["best_epoch_le_5"]),
        "n_best_epoch_le_5_and_falling": sum(
            1 for r in arch if r["best_epoch_le_5"] and r["train_mse_still_falling"]),
        "n_still_falling": sum(1 for r in arch if r["train_mse_still_falling"])},
    "n_stopped_exactly_at_30_epoch_floor": len(floor_runs),
    "n_best_epoch_le_5_with_training_loss_still_falling": len(early_runs),
    "n_train_mse_still_falling_at_stop": len(falling),
    "n_flagged_best_epoch_is_first": len(first),
    "epoch_floor_runs": [r["run_id"] for r in floor_runs],
    "early_checkpoint_runs": [
        {k: r[k] for k in ("run_id", "dataset", "regime", "arm", "setting", "fold",
                           "best_epoch", "epochs_run", "train_mse_first",
                           "train_mse_last", "val_mse_at_best", "val_mse_last", "mse")}
        for r in sorted(early_runs, key=lambda x: (x["dataset"], x["regime"],
                                                   x["setting"], x["fold"]))],
}
print(json.dumps({k: v for k, v in census.items()
                  if not isinstance(v, list)}, indent=1))
print("\nruns with best_epoch <= 5 and the training loss still falling:")
for r in census["early_checkpoint_runs"]:
    print(f"  {r['run_id']}  best_epoch={r['best_epoch']}/{r['epochs_run']} "
          f"train {r['train_mse_first']:.4f}->{r['train_mse_last']:.4f} "
          f"val@best={r['val_mse_at_best']:.4f} val@last={r['val_mse_last']:.4f} "
          f"test_mse={r['mse']:.6f}")

# ------------------------------------------------- fold-influence DIAGNOSTIC (not a mean)
diag = []
for ds, rg, st in [("kiba", "colddrug", "M1_deepdta")]:
    q = (pf.filter((pl.col("dataset") == ds) & (pl.col("regime") == rg)
                   & (pl.col("setting") == st) & pl.col("arm").is_null()).sort("fold"))
    v = np.asarray(q["mse"].to_list(), dtype=np.float64)
    folds = q["fold"].to_list()
    be = q["best_epoch"].to_list()
    for i, f in enumerate(folds):
        keep = np.delete(v, i)
        diag.append({
            "dataset": ds, "regime": rg, "setting": st, "left_out_fold": f,
            "left_out_best_epoch": be[i], "left_out_mse": float(v[i]),
            "published_all_folds_mean": float(v.mean()),
            "published_all_folds_sd": float(v.std(ddof=1)),
            "leave_one_out_mean": float(keep.mean()),
            "leave_one_out_sd": float(keep.std(ddof=1)),
            "shift": float(keep.mean() - v.mean()),
            "status": "DIAGNOSTIC ONLY -- design 8.4.1 G5 forbids publishing a mean over "
                      "folds filtered on an outcome-correlated criterion; this row "
                      "quantifies one fold's influence and is never an alternative mean",
        })
print("\nfold-influence diagnostic, kiba/colddrug M1_deepdta "
      f"(published all-folds mean {diag[0]['published_all_folds_mean']:.6f} +- "
      f"{diag[0]['published_all_folds_sd']:.6f}):")
for r in diag:
    print(f"  without fold {r['left_out_fold']} (best_epoch {r['left_out_best_epoch']}, "
          f"mse {r['left_out_mse']:.6f}): mean {r['leave_one_out_mean']:.6f} +- "
          f"{r['leave_one_out_sd']:.6f}  (shift {r['shift']:+.6f})")

(CACHE / "convergence.json").write_text(
    json.dumps({"census": census, "per_run": rows, "fold_influence": diag}, indent=1),
    encoding="utf-8")
print("\nwrote convergence.json")
