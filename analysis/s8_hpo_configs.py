"""Stage 8 -- audit-5 M3: the per-cell equal-budget census, for EVERY setting.

design 10.1 D2 printed the distinct-configuration count for the two DeepDTA cells only.
The audit's point is that the count is a *within-cell* comparability statement: in
`kiba/colddrug` and `kiba/coldtarget` the primary comparator `C1b_rf_ecfp_aac` searched
10 distinct configurations against 12 for `M2_graphdta`/`M3_mlp`, and that asymmetry is
invisible in the current disclosure. This stage reads all 42 Optuna `study.db` files and
reports, per cell: terminal trials (COMPLETE + PRUNED, design 6.4's `budget_equal`
definition), distinct parameter vectors among them, and the duplicate structure.

Nothing is estimated: if a study is unreadable the cell is reported as not computable.
"""
import json
import sqlite3
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
HPO = C.RUNS / "hpo"
TERMINAL = ("COMPLETE", "PRUNED")


def read_study(db: Path) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        trials = con.execute(
            "SELECT trial_id, number, state FROM trials ORDER BY trial_id").fetchall()
        params = {}
        for tid, name, val, dist in con.execute(
                "SELECT trial_id, param_name, param_value, distribution_json "
                "FROM trial_params"):
            params.setdefault(tid, {})[name] = (val, dist)
        values = {}
        for tid, val in con.execute(
                "SELECT trial_id, value FROM trial_values"):
            values[tid] = val
        # design 6.4 item 4 makes the per-cell EPOCHS CONSUMED mandatory (audit 6 M5).
        # `hpo_selected.json`'s `epochs_consumed_this_invocation` cannot supply it: it
        # counts one invocation only and is 0 for 41 of the 42 cells, because the
        # studies were created in earlier invocations. The study's own
        # `trial_intermediate_values` table holds one row per (trial, epoch) reported to
        # the ASHA pruner, so the epochs actually consumed are counted there instead.
        steps = {}
        for tid, step in con.execute(
                "SELECT trial_id, step FROM trial_intermediate_values"):
            steps.setdefault(tid, []).append(step)
    finally:
        con.close()
    return {"trials": trials, "params": params, "values": values, "steps": steps}


def vector(p: dict) -> tuple:
    return tuple(sorted((k, round(float(v), 12)) for k, (v, _d) in p.items()))


rows = []
for d in sorted(HPO.iterdir()):
    db = d / "study.db"
    if not db.is_file():
        print(f"!! {d.name}: no study.db -- NOT COMPUTABLE")
        rows.append({"cell": d.name, "computable": False,
                     "reason": "study.db missing"})
        continue
    st = read_study(db)
    states = {}
    for tid, number, state in st["trials"]:
        states.setdefault(state, []).append(tid)
    term_ids = [t for s in TERMINAL for t in states.get(s, [])]
    vecs = [vector(st["params"].get(t, {})) for t in term_ids]
    distinct = sorted(set(vecs))
    dup_groups = {}
    for t, v in zip(term_ids, vecs):
        dup_groups.setdefault(v, []).append(t)
    dups = {str(k): v for k, v in dup_groups.items() if len(v) > 1}
    parts = d.name.split("_")
    ds, rg, setting = parts[0], parts[1], "_".join(parts[2:])
    ep = st["steps"]
    epochs_total = sum(len(v) for v in ep.values())
    epochs_per_trial = {t: len(ep.get(t, [])) for t in term_ids}
    rows.append({
        "epochs_consumed_total": epochs_total,
        "epochs_consumed_terminal_trials": sum(epochs_per_trial.values()),
        "epochs_per_trial_min": (min(epochs_per_trial.values())
                                 if epochs_per_trial else None),
        "epochs_per_trial_max": (max(epochs_per_trial.values())
                                 if epochs_per_trial else None),
        "epochs_source": ("study.db trial_intermediate_values (one row per epoch "
                          "reported to the ASHA pruner)"),
        "cell": d.name, "dataset": ds, "regime": rg, "setting": setting,
        "computable": True,
        "n_trials_total": len(st["trials"]),
        "n_terminal_trials": len(term_ids),
        "state_census": {k: len(v) for k, v in sorted(states.items())},
        "n_distinct_configurations": len(distinct),
        "n_duplicated_vectors": len(dups),
        "n_trials_in_duplicate_groups": sum(len(v) for v in dups.values()),
        "duplicate_group_sizes": sorted((len(v) for v in dups.values()), reverse=True),
        "param_names": sorted({k for v in vecs for k, _ in v}),
        "budget_equal_12_terminal": len(term_ids) == 12,
        "study_db": str(db.relative_to(C.EXP)),
        "study_db_mtime": db.stat().st_mtime,
    })
    print(f"{d.name:42s} terminal={len(term_ids):3d} distinct="
          f"{len(distinct):3d} states={rows[-1]['state_census']}")

ok = [r for r in rows if r.get("computable")]
summary = {
    "n_studies": len(rows),
    "n_terminal_trials_total": sum(r["n_terminal_trials"] for r in ok),
    "n_distinct_total": sum(r["n_distinct_configurations"] for r in ok),
    "cells_below_12_distinct": sorted(
        [(r["cell"], r["n_distinct_configurations"]) for r in ok
         if r["n_distinct_configurations"] < 12], key=lambda t: t[1]),
    "cells_not_12_terminal": [(r["cell"], r["n_terminal_trials"]) for r in ok
                              if r["n_terminal_trials"] != 12],
}
print("\nSUMMARY", json.dumps(summary, indent=1))
(CACHE / "hpo_configs.json").write_text(
    json.dumps({"per_cell": rows, "summary": summary}, indent=1), encoding="utf-8")
print("wrote hpo_configs.json")
