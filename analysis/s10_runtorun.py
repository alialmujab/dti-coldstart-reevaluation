"""Stage 10 -- design 10.3: the four accidental repeat runs, the measured run-to-run
movement, the selection asymmetry, and the required substitution sensitivity.

Everything here is read from artefacts: the four archived repeats under
`rerun-archive-kiba-colddrug-M1-deepdta/stray-duplicates-84f435f/` and their published
counterparts in `runs/`.

What this stage MUST NOT produce, per design 10.3 item 2 -- and does not: no mean of the
four differences, no SD, no standard error, no confidence interval, no "+-", no sqrt(n)
reduction, no extrapolation beyond the cells measured. The only summary emitted is the
MAXIMUM absolute movement, reported as a demonstrated LOWER bound ("movement reaches X"),
plus the two scale-free forms that design 10.3 item 4 allows to travel (fraction of the
cell mean; multiple of the printed fold-to-fold SD).

The substitution sensitivity (item 5) swaps ALL FOUR repeats for their published
counterparts at once -- a complete, pre-specified swap, never a per-run choice -- and
recomputes the affected cell means and the affected primary tests. It is a sensitivity
analysis: the published numbers remain the original sweep.
"""
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
pf = C.per_fold()
ARCHIVE = (C.EXP.parent / "rerun-archive-kiba-colddrug-M1-deepdta"
           / "stray-duplicates-84f435f")

# the repeats, named from the archive rather than assumed: every directory holding a
# metrics.json is a complete repeat; every directory without one is an aborted shell
repeats, shells = [], []
for d in sorted(ARCHIVE.iterdir()):
    if not d.is_dir():
        continue
    (repeats if (d / "metrics.json").is_file() else shells).append(d)
print(f"archive: {len(repeats)} complete repeats, {len(shells)} aborted shells")


def cell_of(run_dir: Path) -> tuple:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return m["dataset"], m["regime"], int(m["fold"]), m["setting"], m


def published_row(ds, rg, fold, setting):
    q = pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                  & (C.pl.col("fold") == fold) & (C.pl.col("setting") == setting)
                  & C.pl.col("arm").is_null())
    if q.height != 1:
        raise AssertionError(f"{ds}/{rg}/f{fold}/{setting}: {q.height} published rows")
    return q.row(0, named=True)


def run_path(run_dir_field: str) -> Path:
    p = Path(run_dir_field)
    if not p.is_absolute():
        p = C.EXP / run_dir_field
    if not (p / "predictions.parquet").is_file():
        p = C.RUNS / Path(run_dir_field).name
    return p


def config_keys_differing(a: Path, b: Path) -> list:
    ca = json.loads((a / "config.json").read_text(encoding="utf-8"))
    cb = json.loads((b / "config.json").read_text(encoding="utf-8"))
    keys = sorted(set(ca) | set(cb))
    return [k for k in keys if json.dumps(ca.get(k), sort_keys=True, default=str)
            != json.dumps(cb.get(k), sort_keys=True, default=str)]


pairs = []
for d in repeats:
    ds, rg, fold, setting, m = cell_of(d)
    pub = published_row(ds, rg, fold, setting)
    pub_dir = run_path(pub["run_dir"])
    rep_cost = m["cost"]
    pub_m = json.loads((pub_dir / "metrics.json").read_text(encoding="utf-8"))
    pairs.append({
        "dataset": ds, "regime": rg, "fold": fold, "setting": setting,
        "published_run_id": pub["run_id"], "repeat_run_id": d.name,
        "published_test_mse": float(pub["mse"]),
        "repeat_test_mse": float(m["metrics"]["test"]["global"]["mse"]),
        "published_best_val_mse": float(pub_m["cost"]["best_val_mse"]),
        "repeat_best_val_mse": float(rep_cost["best_val_mse"]),
        "published_best_epoch": int(pub_m["cost"]["best_epoch"]),
        "repeat_best_epoch": int(rep_cost["best_epoch"]),
        "published_epochs_run": int(pub_m["cost"]["epochs_run"]),
        "repeat_epochs_run": int(rep_cost["epochs_run"]),
        "config_keys_differing": config_keys_differing(pub_dir, d),
        "repeat_dir": str(d),
    })
    p = pairs[-1]
    p["difference_test_mse"] = p["repeat_test_mse"] - p["published_test_mse"]
    p["difference_val_mse"] = p["repeat_best_val_mse"] - p["published_best_val_mse"]
    p["published_better_on_val"] = p["published_best_val_mse"] < p["repeat_best_val_mse"]
    p["published_better_on_test"] = p["published_test_mse"] < p["repeat_test_mse"]

pairs.sort(key=lambda p: (p["dataset"], p["regime"], p["fold"], p["setting"]))
for p in pairs:
    print(f"{p['dataset']}/{p['regime']} f{p['fold']} {p['setting']}: "
          f"published {p['published_test_mse']:.6f} vs repeat {p['repeat_test_mse']:.6f} "
          f"(diff {p['difference_test_mse']:+.6f}); best epoch "
          f"{p['published_best_epoch']} -> {p['repeat_best_epoch']}; "
          f"config keys differing: {p['config_keys_differing']}")

# ------------------------------------------------------------------ the bound itself
abs_diffs = [abs(p["difference_test_mse"]) for p in pairs]
bound = max(abs_diffs)
worst = pairs[int(np.argmax(abs_diffs))]

# the two scale-free forms design 10.3 item 4 allows to travel
cm = pf.filter((C.pl.col("dataset") == worst["dataset"])
               & (C.pl.col("regime") == worst["regime"])
               & (C.pl.col("setting") == worst["setting"])
               & C.pl.col("arm").is_null()).sort("fold")
cell_mean = float(np.mean(cm["mse"].to_list()))
cell_sd = float(np.std(cm["mse"].to_list(), ddof=1))

bound_block = {
    "statement": ("run-to-run movement under cudnn.benchmark=True, at a fixed "
                  "configuration, fixed seed and fixed code generation, REACHES this "
                  "magnitude in test MSE on these cells"),
    "is_lower_bound_on_magnitude": True,
    "max_abs_movement_test_mse": bound,
    "attained_on": {k: worst[k] for k in ("dataset", "regime", "fold", "setting",
                                          "published_run_id", "repeat_run_id")},
    "as_fraction_of_that_cell_mean": bound / cell_mean,
    "that_cell_mean": cell_mean,
    "as_multiple_of_that_cell_fold_sd": bound / cell_sd,
    "that_cell_fold_sd": cell_sd,
    "n_pairs": len(pairs),
    "forbidden_and_not_computed": [
        "mean of the differences", "SD", "standard error", "confidence interval",
        "any +- notation", "sqrt(n) reduction for the five-fold cell means",
        "extrapolation to Davis, the cold regimes, M3_mlp, the RF or the analytic "
        "references"],
    "wording_rule": ("'reaches', never 'does not exceed' and never 'within +-': four "
                     "observations can show a magnitude is attained and cannot cap it"),
}
print(f"\nBOUND: movement REACHES {bound:.6f} test MSE on "
      f"{worst['dataset']}/{worst['regime']} f{worst['fold']} {worst['setting']} "
      f"= {100 * bound / cell_mean:.1f} % of that cell mean ({cell_mean:.6f}) "
      f"= {bound / cell_sd:.1f}x its fold-to-fold SD ({cell_sd:.6f})")

# ------------------------------------------------------------- the selection asymmetry
n_val = sum(1 for p in pairs if p["published_better_on_val"])
n_test = sum(1 for p in pairs if p["published_better_on_test"])
asym = {
    "n_pairs": len(pairs),
    "published_better_on_validation": n_val,
    "published_better_on_test": n_test,
    "two_sided_probability_all_same_way_under_no_difference_null": 2.0 ** (
        -(len(pairs) - 1)),
    "selection_basis": ("provenance, not value: the published runs are the original "
                        "2026-12-12/13 sweep and the repeats produced by the unintended "
                        "retraining were archived; the basis was fixed and stated before "
                        "any of the eight numbers was compared (PROVENANCE.md)"),
    "interpretation": ("arithmetic, not evidence of integrity: consistent with chance "
                       "and equally consistent with a mild favourable selection, and "
                       "the data cannot separate them"),
    "consequence": ("the published figures may be optimistic by up to the measured "
                    "amount; never a symmetric +- error bar, and no figure may draw it "
                    "as a two-sided whisker"),
}
print(f"\nASYMMETRY: published run is better on validation in {n_val} of {len(pairs)} "
      f"pairs and on test in {n_test} of {len(pairs)}; "
      f"P(all same way | no difference) = {asym['two_sided_probability_all_same_way_under_no_difference_null']:.4f} "
      "two-sided")

# ------------------------------------------- substitution sensitivity (item 5), all four
SUB = {(p["dataset"], p["regime"], p["fold"], p["setting"]): Path(p["repeat_dir"])
       for p in pairs}


def dirs_for(ds, rg, setting, substituted: bool):
    q = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                   & (C.pl.col("setting") == setting) & C.pl.col("arm").is_null())
         .sort("fold"))
    out = []
    for r in q.iter_rows(named=True):
        key = (ds, rg, int(r["fold"]), setting)
        out.append(SUB[key] if (substituted and key in SUB)
                   else run_path(r["run_dir"]))
    return out


affected = sorted({(p["dataset"], p["regime"], p["setting"]) for p in pairs})
cell_means = []
for ds, rg, setting in affected:
    q = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                   & (C.pl.col("setting") == setting) & C.pl.col("arm").is_null())
         .sort("fold"))
    pub_vals, sub_vals, swapped = [], [], []
    for r in q.iter_rows(named=True):
        key = (ds, rg, int(r["fold"]), setting)
        pub_vals.append(float(r["mse"]))
        if key in SUB:
            m = json.loads((SUB[key] / "metrics.json").read_text(encoding="utf-8"))
            sub_vals.append(float(m["metrics"]["test"]["global"]["mse"]))
            swapped.append(int(r["fold"]))
        else:
            sub_vals.append(float(r["mse"]))
    cell_means.append({
        "dataset": ds, "regime": rg, "setting": setting,
        "folds_substituted": swapped,
        "published_fold_mse": pub_vals,
        "substituted_fold_mse": sub_vals,
        "published_cell_mean": float(np.mean(pub_vals)),
        "substituted_cell_mean": float(np.mean(sub_vals)),
        "movement": float(np.mean(sub_vals) - np.mean(pub_vals)),
        "published_cell_sd": float(np.std(pub_vals, ddof=1)),
        "substituted_cell_sd": float(np.std(sub_vals, ddof=1)),
    })
    c = cell_means[-1]
    print(f"\nCELL MEAN {ds}/{rg}/{setting}: published {c['published_cell_mean']:.6f} "
          f"-> substituted {c['substituted_cell_mean']:.6f} "
          f"(movement {c['movement']:+.6f}; folds swapped {swapped})")

# the primary tests touched by those cells, recomputed with the complete swap
PRIMARY = [(a, b) for a, b, *_ in
           [(f["setting_a"], f["setting_b"]) for f in S.declared_family()]]
tests = []
t0 = time.time()
for ds, rg, setting in affected:
    for a, b in PRIMARY:
        if a != setting:
            continue
        da_p, db_p = dirs_for(ds, rg, a, False), dirs_for(ds, rg, b, False)
        da_s, db_s = dirs_for(ds, rg, a, True), dirs_for(ds, rg, b, True)
        pub = S.compare_from_runs(da_p, db_p, rg, metrics=("mse",))["results"]["mse"]
        sub = S.compare_from_runs(da_s, db_s, rg, metrics=("mse",))["results"]["mse"]
        tests.append({
            "dataset": ds, "regime": rg, "setting_a": a, "setting_b": b,
            "published_estimate": pub.estimate,
            "published_ci": [pub.ci_low, pub.ci_high],
            "published_p": pub.p_value,
            "substituted_estimate": sub.estimate,
            "substituted_ci": [sub.ci_low, sub.ci_high],
            "substituted_p": sub.p_value,
            "movement": sub.estimate - pub.estimate,
            "sign_preserved": (pub.estimate > 0) == (sub.estimate > 0),
            "zero_excluded_published": not (pub.ci_low <= 0 <= pub.ci_high),
            "zero_excluded_substituted": not (sub.ci_low <= 0 <= sub.ci_high),
        })
        t = tests[-1]
        print(f"[{time.time()-t0:6.1f}s] {ds}/{rg} {a} vs {b}: "
              f"published {t['published_estimate']:+.6f} -> substituted "
              f"{t['substituted_estimate']:+.6f} (movement {t['movement']:+.6f}); "
              f"sign preserved={t['sign_preserved']}; zero excluded "
              f"{t['zero_excluded_published']} -> {t['zero_excluded_substituted']}",
              flush=True)

out = {
    "pairs": pairs,
    "bound": bound_block,
    "selection_asymmetry": asym,
    "substitution_sensitivity": {
        "design_ref": "design.md 10.3 item 5",
        "swap": ("ALL FOUR archived repeats substituted for their published "
                 "counterparts at once -- a complete, pre-specified swap, never a "
                 "per-run choice. Folds with no repeat keep their published run."),
        "status": ("SENSITIVITY ONLY: the published numbers remain the original sweep"),
        "cell_means": cell_means,
        "primary_tests": tests,
    },
    "aborted_shells": [d.name for d in shells],
}
(CACHE / "runtorun.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nwrote runtorun.json")
