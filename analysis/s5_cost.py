"""Stage 5 -- the cost table, harvested from each run's own metrics.json `cost` block.

`per_fold.csv` carries `train_seconds` and `n_parameters` but not the inference timing,
which only exists inside `metrics.json` as `inference_seconds_per_2048_pairs`. It is read
from there rather than estimated.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C

CACHE = Path(__file__).resolve().parent / "cache"
pf = C.per_fold()

rows = []
for r in pf.iter_rows(named=True):
    d = Path(r["run_dir"])
    if not (d / "metrics.json").is_file():
        d = C.RUNS / Path(r["run_dir"]).name
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    cost = m.get("cost", {})
    rows.append({"dataset": r["dataset"], "regime": r["regime"], "arm": r["arm"],
                 "setting": r["setting"], "fold": r["fold"],
                 "n_parameters": cost.get("n_parameters"),
                 "train_seconds": cost.get("train_seconds"),
                 "epochs_run": cost.get("epochs_run"),
                 "best_epoch": cost.get("best_epoch"),
                 "inference_seconds_per_2048_pairs":
                     cost.get("inference_seconds_per_2048_pairs"),
                 "max_allocated_gb": cost.get("max_allocated_gb"),
                 "device": cost.get("device"),
                 "floor_ratio_val": cost.get("floor_ratio_val"),
                 "run_id": r["run_id"]})

main = [x for x in rows if x["regime"] in C.REGIMES]
agg = {}
for x in main:
    k = (x["dataset"], x["setting"])
    a = agg.setdefault(k, {"train": [], "inf": [], "params": set(), "ep": [],
                           "dev": set(), "vram": []})
    if x["train_seconds"] is not None:
        a["train"].append(x["train_seconds"])
    if x["inference_seconds_per_2048_pairs"] is not None:
        a["inf"].append(x["inference_seconds_per_2048_pairs"])
    if x["n_parameters"] is not None:
        a["params"].add(x["n_parameters"])
    if x["epochs_run"] is not None:
        a["ep"].append(x["epochs_run"])
    if x["device"]:
        a["dev"].add(x["device"])
    if x["max_allocated_gb"] is not None:
        a["vram"].append(x["max_allocated_gb"])

out = []
for (ds, st), a in sorted(agg.items()):
    out.append({
        "dataset": ds, "setting": st, "n_runs": len(a["train"]) or None,
        "n_parameters_min": min(a["params"]) if a["params"] else None,
        "n_parameters_max": max(a["params"]) if a["params"] else None,
        "train_seconds_mean": float(np.mean(a["train"])) if a["train"] else None,
        "train_seconds_sd": float(np.std(a["train"], ddof=1)) if len(a["train"]) > 1 else None,
        "train_seconds_total": float(np.sum(a["train"])) if a["train"] else None,
        "epochs_run_mean": float(np.mean(a["ep"])) if a["ep"] else None,
        "inference_seconds_per_2048_pairs_mean":
            float(np.mean(a["inf"])) if a["inf"] else None,
        "inference_seconds_per_2048_pairs_sd":
            float(np.std(a["inf"], ddof=1)) if len(a["inf"]) > 1 else None,
        "max_allocated_gb_max": max(a["vram"]) if a["vram"] else None,
        "device": "/".join(sorted(a["dev"])) if a["dev"] else None})
    print(out[-1])

(CACHE / "cost.json").write_text(json.dumps({"per_run": rows, "per_cell": out},
                                            indent=1), encoding="utf-8")
print("wrote cost.json")
