"""
a5_control.py -- the A5 confound control of design.md 8.2 (REVISION 2) and the
generator of its four manifests (design 8.5; hand-offs 9a and 9b).

Per design R10 this script is the AUTHORITATIVE generator for the four A5 manifests
(`src/data_splits.py` remains authoritative for the six main ones). It therefore obeys
design 4.4: manifests are artefacts written once, training code only loads them.

------------------------------------------------------------------ the construction
For each parent cold fold k (grouping unit u = drug_group for C1, target_group for C2):

    E(k) = test_pairs(cold fold k) INTERSECT test_pairs(random fold k)   shared eval set
    V(k) = val_pairs(cold fold k)                                        shared val set
    S(k) = pairs(U_te(k)) \\ E(k)        U_te(k) = the cold fold's held-out entities
    F(k) subset of U_tr(k)              fillers, |U_te(k) union F(k)| = |U_tr(k)|
    N*(k) = min( |train_pairs(cold k)| , |S(k)| + max pairs from |U_tr|-|U_te| fillers )

    COLD : parent cold training pairs, subsampled to N*   -> evaluated entities UNSEEN
    WARM : S(k) union pairs(F(k)), subsampled to N*       -> evaluated entities SEEN
    FULL : the parent RANDOM fold k's training pairs      -> reused from the main grid

COLD and WARM are matched exactly on training-pair count, distinct training entities
of the grouping side, other-side coverage, validation set, evaluation set and
hyperparameters (both use the parent cold regime's HPO configuration -- no new HPO).
They differ in exactly one thing: whether the evaluated entities appear in training.

    T_E = MSE_COLD(E) - MSE_FULL(E)        shared-evaluation-set total gap
    nu  = MSE_COLD(E) - MSE_WARM(E)        NOVELTY
    delta = MSE_WARM(E) - MSE_FULL(E)      SIZE + DIVERSITY
    nu + delta = T_E                       arithmetically exact (same pairs)

`assert_identity` in configs/a5.json makes `|nu + delta - T_E| > identity_tolerance`
FAIL the aggregation (design 8.5.5 / 12 hand-off 9b). T_E is NOT the main table's
between-regime gap; a reconciliation column reports MSE_COLD on the full cold test
fold beside MSE_COLD(E) (design 8.2.2).

Cost: FULL is free (re-analysis of the random run's predictions.parquet restricted to
E(k)); COLD is free wherever the deficit is within `cold_arm_reuse_tolerance_frac`
(all of KIBA). Trained runs = 48 WARM + the Davis matched-COLD runs.

CLI
    python a5_control.py --dry-run        # reproduce the design 8.2.4 feasibility table
    python a5_control.py --build          # write the four manifests + audits, restamp
                                          # MANIFEST.sha256, mark the old files superseded
    python a5_control.py --run            # the A5 runs (resumable)
    python a5_control.py --decompose      # results/a5_decomposition.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

import utils
from utils import CFG, repo_path, sha256_file, write_json

import aggregate as agg
import data as datamod
import metrics as M

SUPERSEDED = ["davis_ctrl-C1_k3.json", "davis_ctrl-C2_k3.json",
              "kiba_ctrl-C1_k3.json", "kiba_ctrl-C2_k3.json"]
A5_REGIMES = ["a5-C1", "a5-C2"]


# ------------------------------------------------------------------------- config
def load_a5_config(path: Path | None = None) -> dict:
    p = Path(path or repo_path("a5_config"))
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing (design 8.5.2)")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if cfg["match_train_pairs"] == "report_deficit":
        print("WARNING: match_train_pairs='report_deficit' is DEBUG ONLY and is "
              "forbidden for publication (design 8.5.2).")
    cfg["_resolved_from"] = str(p)
    cfg["_sha256"] = sha256_file(p)
    return cfg


def parent_regime_key(control: str) -> str:
    return {"C1": "colddrug", "C2": "coldtarget"}[control]


def grouping_attr(control: str) -> str:
    return {"C1": "drug_groups", "C2": "target_groups"}[control]


def other_attr(control: str) -> str:
    return {"C1": "target_groups", "C2": "drug_groups"}[control]


# ------------------------------------------------------------- fold-level mechanics
def _y_bins(y: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.unique(np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.digitize(y, qs, right=True)


def _stratified_subsample(
    pool: np.ndarray, target_n: int, keys: list[np.ndarray], y: np.ndarray,
    n_bins: int, seed: int, stratify_on: list[str],
) -> np.ndarray:
    """Seeded subsample of `pool` to exactly `target_n` pairs.

    design 8.5.2 `stratify_subsample_on = ["entity", "y_bin"]`: every entity that
    occurs in the pool (grouping side AND other side, so coverage is preserved) keeps
    at least one pair, and the y-bin histogram of the pool is preserved in the rest.
    """
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool, dtype=np.int64)
    if target_n >= pool.size:
        return np.sort(pool)
    protected: list[int] = []
    if "entity" in stratify_on:
        for key in keys:                     # grouping side first, then other side
            vals = key[pool]
            order = rng.permutation(pool.size)
            seen: set = set()
            for j in order:
                v = vals[j]
                if v not in seen:
                    seen.add(v)
                    protected.append(int(pool[j]))
    protected = np.unique(np.asarray(protected, dtype=np.int64))
    if protected.size > target_n:            # cannot protect everything: keep a seeded
        protected = np.sort(rng.choice(protected, size=target_n, replace=False))
        return protected
    rest = np.setdiff1d(pool, protected, assume_unique=False)
    need = target_n - protected.size
    if need <= 0:
        return np.sort(protected)
    if "y_bin" in stratify_on and rest.size:
        bins = _y_bins(y, n_bins)[rest]        # global bin edges, so folds are comparable
        take: list[np.ndarray] = []
        uniq, counts = np.unique(bins, return_counts=True)
        quota = np.floor(counts / rest.size * need).astype(int)
        for b, q in zip(uniq, quota):
            cand = rest[bins == b]
            q = min(q, cand.size)
            if q > 0:
                take.append(rng.choice(cand, size=q, replace=False))
        chosen = np.concatenate(take) if take else np.array([], dtype=np.int64)
        short = need - chosen.size
        if short > 0:
            leftover = np.setdiff1d(rest, chosen)
            chosen = np.concatenate([chosen,
                                     rng.choice(leftover, size=short, replace=False)])
    else:
        chosen = rng.choice(rest, size=need, replace=False)
    return np.sort(np.concatenate([protected, chosen]))


def _select_fillers(
    bundle, control: str, U_tr: np.ndarray, U_te: np.ndarray, S: np.ndarray,
    n_fill: int, other_target: set, seed: int,
) -> tuple[np.ndarray, dict]:
    """design 8.5.2 `filler_selection = "coverage_then_lpt_degree"`.

    Coverage first: pick fillers that bring in the other-side entities the WARM arm
    would otherwise miss (greedy set cover, ties by descending degree, seeded).
    Then fill the remaining slots by descending degree, which maximises the WARM
    capacity and so minimises any training-pair deficit.
    """
    g = getattr(bundle, grouping_attr(control))
    o = getattr(bundle, other_attr(control))
    rng = np.random.default_rng(seed)
    pairs_of = {e: np.flatnonzero(g == e) for e in U_tr}
    degree = {e: int(p.size) for e, p in pairs_of.items()}
    covers = {e: set(o[p].tolist()) for e, p in pairs_of.items()}

    have = set(o[S].tolist())
    missing = set(other_target) - have
    chosen: list = []
    cand = list(U_tr)
    jitter = {e: float(rng.random()) for e in cand}
    while missing and len(chosen) < n_fill:
        best = max(cand, key=lambda e: (len(covers[e] & missing), degree[e], jitter[e]))
        if not (covers[best] & missing):
            break
        chosen.append(best)
        cand.remove(best)
        missing -= covers[best]
        have |= covers[best]
    cand.sort(key=lambda e: (-degree[e], jitter[e]))
    for e in cand:
        if len(chosen) >= n_fill:
            break
        chosen.append(e)
    chosen_arr = np.array(sorted(chosen), dtype=object)
    warm_pool = np.sort(np.concatenate(
        [S] + [pairs_of[e] for e in chosen])) if len(chosen) else np.sort(S)
    info = {
        "n_fillers": len(chosen),
        "n_fillers_requested": int(n_fill),
        "coverage_missing_after_selection": len(set(other_target) - set(o[warm_pool].tolist())),
        "warm_pool_pairs": int(warm_pool.size),
    }
    return chosen_arr, {"pool": warm_pool, **info}


def build_fold(bundle, control: str, k: int, a5cfg: dict, splits_dir: Path | None,
               log) -> dict:
    """One fold entry of the A5 manifest (design 8.5.3)."""
    ds = bundle.name
    regime = parent_regime_key(control)
    cold = datamod.load_fold(ds, regime, k, splits_dir)
    rnd = datamod.load_fold(ds, "random", k, splits_dir)
    g = getattr(bundle, grouping_attr(control))
    o = getattr(bundle, other_attr(control))
    y = bundle.y
    seeds = {
        "eval_subset": int(a5cfg["master_seed"]) + 11 * k,
        "filler": int(a5cfg["master_seed"]) + 23 * k + (0 if control == "C1" else 7),
        "subsample_cold": int(a5cfg["master_seed"]) + 31 * k,
        "subsample_warm": int(a5cfg["master_seed"]) + 47 * k,
    }

    # --- every configurable switch is honoured or refused LOUDLY (audit MAJOR-4):
    #     a parameter that is silently ignored would let the paper report a match it
    #     never performed.
    if a5cfg["eval_set_source"] != "intersect_random_test":
        raise NotImplementedError(
            f"eval_set_source={a5cfg['eval_set_source']!r} is specified in design "
            "8.5.2 but costs a trained FULL arm per cell, which is NOT budgeted "
            "(design 10 R9c). Refusing silently to spend it.")
    if a5cfg["val_set"] != "inherit_parent_cold_val":
        raise NotImplementedError(
            f"val_set={a5cfg['val_set']!r}: revision 2/3 support only "
            "'inherit_parent_cold_val', which is what keeps the COLD and WARM "
            "validation sets identical (design 8.5.2).")
    if "tolerance_pp" in a5cfg:
        raise KeyError(
            "tolerance_pp was removed by design.md revision 4 (E8): it is section "
            "4.2's pair-fraction tolerance and A5 performs no pair-fraction "
            "balancing. Delete it from configs/a5.json.")
    if "match_distinct_entities" in a5cfg:
        # design revision 4, E8: the key is DELETED from the design and from
        # configs/a5.json -- it was an unimplemented duplicate of
        # match_train_pairs="exact_by_extra_entities", which is implemented. Refusing
        # it loudly stops a stale config from promising a knob that does not exist.
        raise KeyError(
            "match_distinct_entities was removed by design.md revision 4 (E8); use "
            "match_train_pairs='exact_by_extra_entities' instead and delete the key "
            "from configs/a5.json")
    if a5cfg["match_other_side_coverage"] not in ("exact", "off"):
        raise KeyError(a5cfg["match_other_side_coverage"])
    if a5cfg["filler_selection"] != "coverage_then_lpt_degree":
        raise NotImplementedError(
            f"filler_selection={a5cfg['filler_selection']!r} is not implemented; "
            "only 'coverage_then_lpt_degree' is (design 8.5.2).")
    wsf = a5cfg["warm_seen_fraction"]
    if not (wsf == "all" or (isinstance(wsf, (int, float)) and 0.0 < float(wsf) <= 1.0)):
        raise ValueError(f"warm_seen_fraction={wsf!r} must be 'all' or a float in (0,1]")
    E = np.intersect1d(cold.test, rnd.test)
    if a5cfg.get("eval_pairs_max"):
        cap = int(a5cfg["eval_pairs_max"])
        if E.size > cap:
            E = np.sort(np.random.default_rng(seeds["eval_subset"]).choice(
                E, size=cap, replace=False))
    if E.size < int(a5cfg["eval_pairs_min"]):
        raise SystemExit(
            f"ABORT: |E({k})| = {E.size} < eval_pairs_min = {a5cfg['eval_pairs_min']} "
            f"for {ds}/{control} (design 8.5.2; R9 fallback needed)")

    V = cold.val
    U_te = np.unique(g[cold.test])
    U_tr = np.unique(g[cold.train])
    S_full = np.setdiff1d(cold.test, E)
    # design 8.2.3 / 8.5.2 `warm_seen_fraction`: by default every pair of an evaluated
    # entity other than E(k) is eligible for WARM training ("all"); a float f
    # subsamples each evaluated entity's own pairs to f of its observed degree, which
    # is the stricter density match § 8.2.3 says a reviewer may ask for.
    seeds["warm_seen_fraction"] = int(a5cfg["master_seed"]) + 59 * k
    if wsf == "all":
        S = S_full
        wsf_applied = None
    else:
        rng_w = np.random.default_rng(seeds["warm_seen_fraction"])
        keep = []
        for e in U_te:
            own = S_full[g[S_full] == e]
            deg = int((g == e).sum())
            take = min(own.size, max(1, int(round(float(wsf) * deg))))
            keep.append(rng_w.choice(own, size=take, replace=False) if own.size else own)
        S = np.sort(np.concatenate(keep)) if keep else S_full
        wsf_applied = float(wsf)
    n_fill = int(U_tr.size - U_te.size)
    other_cold = set(o[cold.train].tolist())
    if a5cfg["match_other_side_coverage"] == "off":
        other_cold = set()                      # debug only, per design 8.5.2

    # --- WARM pool and capacity
    fillers, finfo = _select_fillers(bundle, control, U_tr, U_te, S, n_fill,
                                     other_cold, seeds["filler"])
    warm_pool = finfo["pool"]
    capacity = int(warm_pool.size)
    n_parent = int(cold.train.size)
    mode = a5cfg["match_train_pairs"]
    if mode == "subsample_both_arms":
        n_star = min(n_parent, capacity)
    elif mode == "exact_by_extra_entities":
        # zero-cost Davis fallback (design 8.2.4 item 4): allow extra fillers so the
        # pair count matches, at the price of extra diversity in WARM (ANTI-CONSERVATIVE)
        extra = []
        pool = warm_pool
        remaining = [e for e in U_tr if e not in set(fillers.tolist())]
        remaining.sort(key=lambda e: -int((g == e).sum()))
        for e in remaining:
            if pool.size >= n_parent:
                break
            pool = np.union1d(pool, np.flatnonzero(g == e))
            extra.append(e)
        warm_pool = pool
        capacity = int(pool.size)
        n_star = min(n_parent, capacity)
        finfo["extra_filler_entities"] = [str(e) for e in extra]
    elif mode == "report_deficit":
        n_star = capacity
    else:
        raise KeyError(f"unknown match_train_pairs={mode!r}")

    deficit_pairs = n_parent - n_star
    deficit_frac = deficit_pairs / n_parent if n_parent else 0.0

    # --- arms
    keys_c = [g, o]
    reuse_cold = deficit_frac <= float(a5cfg["cold_arm_reuse_tolerance_frac"])
    if reuse_cold:
        # m9: do not compute a subsample that is then thrown away, and do not record
        # a seed that influenced nothing
        cold_train = np.sort(cold.train)
        seeds.pop("subsample_cold", None)
    else:
        cold_train = _stratified_subsample(
            cold.train, n_star, keys_c, y, int(a5cfg["n_y_bins"]),
            seeds["subsample_cold"], a5cfg["stratify_subsample_on"])
    warm_train = _stratified_subsample(warm_pool, n_star, keys_c, y,
                                       int(a5cfg["n_y_bins"]), seeds["subsample_warm"],
                                       a5cfg["stratify_subsample_on"])

    warm_seen_frac = {}
    if U_te.size:
        fr = []
        for e in U_te:
            tot = int((g == e).sum())
            got = int((g[warm_train] == e).sum())
            fr.append(got / tot if tot else 0.0)
        warm_seen_frac = {"min": float(np.min(fr)), "median": float(np.median(fr)),
                          "max": float(np.max(fr))}

    arms = {
        "cold": {
            "source": "reuse_main_grid" if reuse_cold else "train",
            "train_pairs": None if reuse_cold else cold_train.tolist(),
            "main_grid_selector": ({"manifest": Path(cold.manifest_path).name,
                                    "regime": regime, "fold": k} if reuse_cold else None),
            "n_train": int(cold_train.size),
            "n_distinct_group_entities": int(np.unique(g[cold_train]).size),
            "n_distinct_other_side_entities": int(np.unique(o[cold_train]).size),
            "group_entities": [str(e) for e in np.unique(g[cold_train])],
        },
        "warm": {
            "source": "train",
            "train_pairs": warm_train.tolist(),
            "main_grid_selector": None,
            "n_train": int(warm_train.size),
            "n_distinct_group_entities": int(np.unique(g[warm_train]).size),
            "n_distinct_other_side_entities": int(np.unique(o[warm_train]).size),
            "group_entities": [str(e) for e in np.unique(g[warm_train])],
            "filler_entities": [str(e) for e in fillers],
            "seen_entities": [str(e) for e in U_te],
            "seen_fraction_per_entity": warm_seen_frac,
            "warm_seen_fraction_config": wsf,
            "warm_seen_fraction_applied": wsf_applied,
            "n_eligible_pairs_S": int(S.size),
            "n_eligible_pairs_S_before_warm_seen_fraction": int(S_full.size),
        },
        "full": {
            "source": "reuse_main_grid",
            "train_pairs": None,
            "main_grid_selector": {"manifest": Path(rnd.manifest_path).name,
                                   "regime": "random", "fold": k},
            "n_train": int(rnd.train.size),
            "n_distinct_group_entities": int(np.unique(g[rnd.train]).size),
            "n_distinct_other_side_entities": int(np.unique(o[rnd.train]).size),
            "group_entities": [str(e) for e in np.unique(g[rnd.train])],
        },
    }

    sE, sV = set(E.tolist()), set(V.tolist())
    matching = {
        "n_parent_train": n_parent,
        "n_eval": int(E.size),
        "warm_capacity": capacity,
        "matched_train_pair_count": int(n_star),
        "deficit_pairs": int(deficit_pairs),
        "deficit_frac": round(float(deficit_frac), 6),
        "cold_arm_source": arms["cold"]["source"],
        "PAIR_COUNT_MATCH_COLD_WARM_EXACT":
            arms["cold"]["n_train"] == arms["warm"]["n_train"],
        "ENTITY_COUNT_MATCH_COLD_WARM_EXACT":
            arms["cold"]["n_distinct_group_entities"]
            == arms["warm"]["n_distinct_group_entities"],
        "OTHER_SIDE_COVERAGE_MATCH_EXACT":
            arms["cold"]["n_distinct_other_side_entities"]
            == arms["warm"]["n_distinct_other_side_entities"],
        # These two are placeholders in the BUILDER: inside it they can only compare a
        # variable with its own source (re-audit RM-3). They are recomputed by
        # `verify_written_manifest()`, which re-reads the manifest FROM DISK against
        # the parent manifests, and the audit file + ALL_CHECKS_PASS use those values.
        "VAL_SET_IDENTICAL": None,
        "EVAL_SET_IDENTICAL": None,
        "EVAL_DISJOINT_FROM_COLD_TRAIN": not (sE & set(cold_train.tolist())),
        "EVAL_DISJOINT_FROM_WARM_TRAIN": not (sE & set(warm_train.tolist())),
        "EVAL_DISJOINT_FROM_FULL_TRAIN": not (sE & set(rnd.train.tolist())),
        "EVAL_SUBSET_OF_PARENT_COLD_TEST": bool(np.isin(E, cold.test).all()),
        "EVAL_SUBSET_OF_RANDOM_TEST": bool(np.isin(E, rnd.test).all()),
        "WARM_CONTAINS_ALL_EVALUATED_ENTITIES":
            set(np.unique(g[E]).tolist()) <= set(np.unique(g[warm_train]).tolist()),
        "COLD_CONTAINS_NO_EVALUATED_ENTITY":
            not (set(np.unique(g[E]).tolist()) & set(np.unique(g[cold_train]).tolist())),
        "EVAL_DISJOINT_FROM_VAL": not (sE & sV),
        "VAL_ENTITIES_DISJOINT_FROM_BOTH_TRAIN_ARMS":
            not (set(np.unique(g[V]).tolist())
                 & (set(np.unique(g[cold_train]).tolist())
                    | set(np.unique(g[warm_train]).tolist()))),
    }
    flags = [k_ for k_, v in matching.items() if isinstance(v, bool)]
    # the two deferred flags are filled by verify_written_manifest(); until then
    # ALL_CHECKS_PASS is provisional and the writer overwrites it
    matching["ALL_CHECKS_PASS"] = all(matching[f] for f in flags)

    log.info("%s %s fold %d: |E|=%d N_parent=%d capacity=%d N*=%d deficit=%.2f%% "
             "cold=%s ALL_CHECKS_PASS=%s", ds, control, k, E.size, n_parent, capacity,
             n_star, 100 * deficit_frac, arms["cold"]["source"],
             matching["ALL_CHECKS_PASS"])

    return {
        "fold": k,
        "parent_cold_fold": k,
        "parent_random_fold": k,
        "eval_pairs": E.tolist(),
        "val_pairs": V.tolist(),
        "matched_train_pair_count": int(n_star),
        "arms": arms,
        "matching": matching,
        "seeds": seeds,
        "filler_selection_info": {k_: v for k_, v in finfo.items() if k_ != "pool"},
        "reconciliation": {
            "n_cold_test_pairs_full_fold": int(cold.test.size),
            "eval_frac_of_cold_test": round(float(E.size / cold.test.size), 6),
        },
    }


def build_manifest(bundle, control: str, a5cfg: dict, splits_dir: Path | None,
                   log) -> dict:
    ds = bundle.name
    regime = parent_regime_key(control)
    cold_name = a5cfg["control_parents"][control]["manifest"].format(ds=ds)
    rnd_name = a5cfg["parent_random_manifest"].format(ds=ds)
    sdir = Path(splits_dir or repo_path("splits"))
    folds = [build_fold(bundle, control, k, a5cfg, splits_dir, log)
             for k in range(int(a5cfg["n_folds"]))]
    return {
        "dataset": ds,
        "regime": "A5",
        "control": control,
        "grouping": a5cfg["control_parents"][control]["grouping"],
        "n_folds": int(a5cfg["n_folds"]),
        "n_pairs_dataset": int(bundle.n_pairs),
        "parent_cold_manifest": cold_name,
        "parent_cold_manifest_sha256": sha256_file(sdir / cold_name),
        "parent_random_manifest": rnd_name,
        "parent_random_manifest_sha256": sha256_file(sdir / rnd_name),
        "config": a5cfg,
        "env": utils.env_report()["packages"] | {
            "generator": "src/a5_control.py",
            "git_commit": utils.git_commit(),
            "created": datetime.now().isoformat(timespec="seconds"),
        },
        "design_ref": "design.md 8.2.1-8.2.6, 8.5",
        "folds": folds,
    }


def verify_written_manifest(path: Path, splits_dir: Path | None = None) -> dict:
    """Re-read an A5 manifest FROM DISK and recompute the two deferred flags against
    the parent manifests (re-audit RM-3).

    The builder cannot check these honestly: inside it `V` *is* `cold.val` and `E`
    *is* `intersect1d(cold.test, rnd.test)`, so any comparison is `x == x`. Reading
    the written file back and comparing it with the parents is a real check: corrupt
    `val_pairs` in the file and `VAL_SET_IDENTICAL` flips to false.

    The function MUTATES the manifest dict it returns (flags + ALL_CHECKS_PASS) and is
    used by `build_all` before the file is finalised, and by `--verify` afterwards.
    """
    path = Path(path)
    man = json.loads(path.read_text(encoding="utf-8"))
    ds, control = man["dataset"], man["control"]
    cold_regime = parent_regime_key(control)
    capped = bool((man.get("config") or {}).get("eval_pairs_max"))
    for entry in man["folds"]:
        k = int(entry["parent_cold_fold"])
        cold = datamod.load_fold(ds, cold_regime, k, splits_dir)
        rnd = datamod.load_fold(ds, "random", int(entry["parent_random_fold"]),
                                splits_dir)
        E = np.asarray(entry["eval_pairs"], dtype=np.int64)
        V = np.asarray(entry["val_pairs"], dtype=np.int64)
        full_intersection = np.intersect1d(cold.test, rnd.test)
        m = entry["matching"]
        m["VAL_SET_IDENTICAL"] = bool(np.array_equal(np.sort(V), np.sort(cold.val)))
        m["EVAL_SET_IDENTICAL"] = bool(
            np.array_equal(np.sort(E), np.sort(full_intersection)))
        m["EVAL_IS_SUBSET_OF_PARENT_INTERSECTION"] = bool(
            np.isin(E, full_intersection).all())
        m["EVAL_CAPPED_BY_CONFIG"] = capped
        m["n_parent_intersection"] = int(full_intersection.size)
        m["verified_from_disk"] = True
        m["verified_against"] = {"cold_manifest": Path(cold.manifest_path).name,
                                 "cold_sha256": cold.manifest_sha256,
                                 "random_manifest": Path(rnd.manifest_path).name,
                                 "random_sha256": rnd.manifest_sha256}
        flags = [kk for kk, vv in m.items() if isinstance(vv, bool)
                 and kk not in ("EVAL_CAPPED_BY_CONFIG", "verified_from_disk",
                                "ALL_CHECKS_PASS")]
        if capped:
            # an intentionally capped E(k) cannot equal the full intersection; the
            # honest-reporting rule of 8.5.3 keeps the flag FALSE with the achieved
            # number beside it and uses the subset flag for the gate instead
            flags = [f for f in flags if f != "EVAL_SET_IDENTICAL"]
        m["ALL_CHECKS_PASS"] = all(m[f] for f in flags)
    return man


def audit_of(man: dict) -> dict:
    folds = []
    for f in man["folds"]:
        m = f["matching"]
        folds.append({"fold": f["fold"],
                      **{k: v for k, v in m.items()}})
    return {
        "manifest": f"{man['dataset']}_a5-{man['control']}_k{man['n_folds']}.json",
        "dataset": man["dataset"],
        "control": man["control"],
        "design_ref": "design.md 8.5.3",
        "ALL_CHECKS_PASS": all(f["ALL_CHECKS_PASS"] for f in folds),
        "n_folds_failing": sum(0 if f["ALL_CHECKS_PASS"] else 1 for f in folds),
        "folds": folds,
    }


# ----------------------------------------------------------------------- dry run
def feasibility_table(a5cfg: dict, datasets: list[str], splits_dir: Path | None,
                      log) -> pl.DataFrame:
    """design 12 hand-off 9a: `--dry-run` reproduces the table of design 8.2.4."""
    rows = []
    for ds in datasets:
        b = datamod.load_bundle(ds)
        g_all = {c: getattr(b, grouping_attr(c)) for c in a5cfg["controls"]}
        for control in a5cfg["controls"]:
            regime = parent_regime_key(control)
            g = g_all[control]
            for k in range(int(a5cfg["n_folds"])):
                cold = datamod.load_fold(ds, regime, k, splits_dir)
                rnd = datamod.load_fold(ds, "random", k, splits_dir)
                E = np.intersect1d(cold.test, rnd.test)
                U_te = np.unique(g[cold.test])
                U_tr = np.unique(g[cold.train])
                S = np.setdiff1d(cold.test, E)
                n_fill = int(U_tr.size - U_te.size)
                o = getattr(b, other_attr(control))
                fillers, finfo = _select_fillers(
                    b, control, U_tr, U_te, S, n_fill,
                    set(o[cold.train].tolist()),
                    int(a5cfg["master_seed"]) + 23 * k + (0 if control == "C1" else 7))
                cap = int(finfo["pool"].size)
                n_parent = int(cold.train.size)
                n_star = min(n_parent, cap)
                deficit = 1 - n_star / n_parent
                rows.append({
                    "dataset": ds, "control": control, "fold": k,
                    "n_parent_train": n_parent, "n_eval": int(E.size),
                    "n_S": int(S.size), "n_U_tr": int(U_tr.size),
                    "n_U_te": int(U_te.size), "n_fillers": n_fill,
                    "warm_capacity": cap, "matched_N_star": n_star,
                    "deficit_pairs": n_parent - n_star,
                    "deficit_pct": round(100 * deficit, 2),
                    "cold_arm": ("reuse_main_grid"
                                 if deficit <= float(a5cfg["cold_arm_reuse_tolerance_frac"])
                                 else "train"),
                })
    tab = pl.DataFrame(rows)
    out = repo_path("results") / "a5_feasibility.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.write_csv(out)
    log.info("wrote %s", out)
    return tab


# -------------------------------------------------------------------- build & stamp
def stamp_superseded(splits_dir: Path | None, log) -> list[str]:
    """design 8.5.4: the old ctrl manifests stay on disk but get SUPERSEDED_BY."""
    sdir = Path(splits_dir or repo_path("splits"))
    done = []
    for name in SUPERSEDED:
        for p in (sdir / name, sdir / name.replace(".json", ".audit.json")):
            if not p.is_file():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            new = name.replace("ctrl-C", "a5-C")
            obj["SUPERSEDED_BY"] = new
            obj["SUPERSEDED_REASON"] = (
                "design.md revision 2, section 8.2 was rewritten and section 8.5.4 "
                "supersedes this file: the old recipe could not match training-pair "
                "count and diversity simultaneously (SIZE_MATCH_EXACT=false, ratio "
                "0.6857). Any run loading this manifest must abort.")
            write_json(p, obj)
            done.append(p.name)
            log.info("stamped SUPERSEDED_BY=%s into %s", new, p.name)
    return done


def regenerate_checksums(splits_dir: Path | None, log) -> Path:
    sdir = Path(splits_dir or repo_path("splits"))
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(sdir.glob("*.json"))]
    out = sdir / "MANIFEST.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("regenerated %s over %d files", out, len(lines))
    return out


def build_all(a5cfg: dict, datasets: list[str], splits_dir: Path | None, log,
              overwrite: bool = False) -> list[Path]:
    sdir = Path(splits_dir or repo_path("splits"))
    written = []
    for ds in datasets:
        b = datamod.load_bundle(ds)
        for control in a5cfg["controls"]:
            out = sdir / f"{ds}_a5-{control}_k{int(a5cfg['n_folds'])}.json"
            if out.exists() and not overwrite:
                raise SystemExit(f"{out.name} exists; pass --overwrite "
                                 "(manifests are artefacts, design 4.4)")
            man = build_manifest(b, control, a5cfg, splits_dir, log)
            # write first, then VERIFY FROM DISK and rewrite with the verified flags
            # (re-audit RM-3): the two deferred flags are only meaningful when
            # recomputed from the written file against the parent manifests
            write_json(out, man)
            man = verify_written_manifest(out, splits_dir)
            audit = audit_of(man)
            if not audit["ALL_CHECKS_PASS"]:
                # design 8.5.3: honest reporting -- the files are still written with
                # the false flag and the achieved numbers, and the RUN is what aborts.
                log.error("%s: ALL_CHECKS_PASS is FALSE on %d fold(s); the manifest is "
                          "written with the false flags and no A5 run may use it",
                          out.name, audit["n_folds_failing"])
            write_json(out, man)
            write_json(out.with_suffix(".audit.json"), audit)
            written += [out, out.with_suffix(".audit.json")]
    stamp_superseded(splits_dir, log)
    regenerate_checksums(splits_dir, log)
    return written


# -------------------------------------------------------------------------- runs
def run_block(a5cfg: dict, datasets: list[str], quick: bool, allow_dirty: bool,
              hpo: dict | None, splits_dir: Path | None = None,
              processed_dir: Path | None = None, run_root: Path | None = None,
              allow_untuned: bool = False, parallel: int = 1,
              allow_failed_trials: bool = False,
              allow_mixed_commits: bool = False) -> list:
    """Run the A5 arms. NOTE: the arms are executed serially on purpose (they are few
    and must be comparable), so `parallel` only influences the cache prebuild policy
    of the caller -- each run records `parallel_workers=1`, which is the truth
    (re-audit RM-10)."""
    import train as trainmod

    log = utils.get_logger("a5.run")
    datamod.verify_manifest_checksums(splits_dir)
    done = agg.completed_cells(run_root)
    settings = [a5cfg["settings_map"][s] for s in a5cfg["settings"]]
    out = []
    for ds in datasets:
        for control in a5cfg["controls"]:
            regime = f"a5-{control}"
            man = datamod.read_manifest(ds, regime, splits_dir)
            for fentry in man["folds"]:
                k = int(fentry["fold"])
                if not fentry["matching"]["ALL_CHECKS_PASS"]:
                    raise SystemExit(
                        f"ABORT: {ds}/{regime} fold {k} has ALL_CHECKS_PASS=false; "
                        "design 8.5.3 forbids running on such a manifest.")
                arms = ["warm"] + (["cold"] if fentry["arms"]["cold"]["source"] == "train"
                                   else [])
                for setting in settings:
                    # design 8.2.1 item 2 / 8.2.3: BOTH arms must carry the parent
                    # cold regime's HPO configuration. "no new HPO" means REUSE, not
                    # fall back: a hyperparameter difference between the arms is
                    # loaded directly into nu and the identity nu+delta=T_E would
                    # still hold, so nothing downstream could ever catch it
                    # (audit C3 part 3).
                    cell = f"{ds}_{parent_regime_key(control)}_{setting}"
                    import run_all as _ra

                    params, src, meta = _ra.resolve_params(
                        ds, parent_regime_key(control), setting, hpo, allow_untuned,
                        allow_failed_trials)
                    if params is None and not allow_untuned:
                        raise SystemExit(
                            f"ABORT: A5 cell {cell} has no tuned configuration to "
                            "reuse (design 8.2.1 item 2).")
                    # the KIBA COLD arm is REUSED from the main grid: verify that the
                    # already-finished run used exactly these parameters, otherwise
                    # the two arms would differ invisibly
                    if fentry["arms"]["cold"]["source"] == "reuse_main_grid":
                        rec = done.get((ds, parent_regime_key(control), k, setting, None))
                        if rec is None:
                            raise SystemExit(
                                f"ABORT: the COLD arm of {ds}/{control}/f{k}/{setting} "
                                "is reused from the main grid, but that main-grid cold "
                                "run does not exist yet. Run the main grid first.")
                        root = Path(run_root or repo_path("runs"))
                        reused = _params_of(root / rec["run_id"])
                        if params is not None and reused != params:
                            raise SystemExit(
                                "ABORT: the reused main-grid COLD run "
                                f"{rec['run_id']} was trained with {reused} while the "
                                f"WARM arm would use {params}. design 8.2.3 requires "
                                "identical hyperparameters across the arms.")
                        if rec.get("params_source") not in (None, src):
                            raise SystemExit(
                                f"ABORT: reused COLD run {rec['run_id']} has "
                                f"params_source={rec['params_source']!r} while the "
                                f"WARM arm would be {src!r}.")
                    for arm in arms:
                        key = (ds, regime, k, setting, arm)
                        resolved = (params if params is not None
                                    else trainmod.default_params(setting))
                        # re-audit RM-1: pass the provenance, or the check degenerates
                        # to `key in done`
                        if agg.cell_is_done(
                            done, key, git_commit=utils.git_commit(),
                            manifest_sha256=datamod.manifest_sha256(ds, regime,
                                                                    splits_dir),
                            params_hash=agg.params_hash(resolved),
                            ignore_commit=allow_mixed_commits,
                        ) and not quick:
                            log.info("skip (done): %s", key)
                            continue
                        res = trainmod.run_one(
                            ds, regime, k, setting, params=params, quick=quick,
                            allow_dirty=allow_dirty, run_root=run_root,
                            splits_dir=splits_dir, processed_dir=processed_dir, arm=arm,
                            params_source=src, hpo_meta=meta,
                            # re-audit RM-10 item 1: these arms are executed SERIALLY
                            # by the loop below, so stamping the configured fan-out
                            # here would be a false provenance record in exactly the
                            # block whose arms must be comparable.
                            parallel_workers=1)
                        out.append(res)
    return out


# ------------------------------------------------------------------- decomposition
def _preds_on(run_dir: Path, pair_ids: np.ndarray) -> np.ndarray:
    """Predictions for exactly `pair_ids`, in that order, from a saved parquet."""
    df = (pl.read_parquet(Path(run_dir) / "predictions.parquet")
          .filter(pl.col("split") == "test")
          .filter(pl.col("pair_id").is_in(pair_ids.tolist())))
    order = {int(p): float(v) for p, v in zip(df["pair_id"].to_list(),
                                              df["y_pred"].to_list())}
    if set(order) != set(pair_ids.tolist()):
        raise SystemExit(f"ABORT: {run_dir} does not cover E(k) exactly")
    return np.asarray([order[int(p)] for p in pair_ids], dtype=np.float64)


MIN_BOOTSTRAP_UNITS = 30          # design 8.4.2 condition 5 (revision 6)


def _t_e_gate(ds: str, control: str, E: np.ndarray, bundle, root: Path,
              cold: dict, warm: dict, full: dict, tol: float, log) -> dict:
    """design 8.4.2 condition 3, decided by `stats.t_e_gate` -- a real grouped
    bootstrap on `T_E`, resampling the control's grouping entity (design 7.1 step 2).

    Returns the gate dict plus the identity residuals, or a `passes = False` dict
    naming the reason when the inference cannot be run at all. It NEVER returns
    `passes = True` without an interval.
    """
    try:
        import stats as S
    except Exception as exc:                       # pragma: no cover
        return {"passes": False, "reason": f"stats module unavailable: {exc!r}",
                "ci_low": None, "ci_high": None, "ci_method": None,
                "identity_residual_max_replicate": None}
    try:
        y = bundle.y[E].astype(np.float64)
        units = (bundle.drug_groups if control == "C1" else bundle.target_groups)[E]
        out = S.a5_fold_inference(
            y,
            _preds_on(root / cold["run_dir"], E),
            _preds_on(root / warm["run_dir"], E),
            _preds_on(root / full["run_dir"], E),
            units, alpha=0.05)
    except SystemExit:
        raise
    except Exception as exc:
        log.error("T_E inference failed: %r", exc)
        return {"passes": False, "reason": f"the T_E bootstrap failed: {exc!r}",
                "ci_low": None, "ci_high": None, "ci_method": None,
                "identity_residual_max_replicate": None}
    g = dict(out["t_e_gate"])
    g["identity_residual_point"] = out["identity_residual_point"]
    g["identity_residual_max_replicate"] = out["identity_residual_max_replicate"]
    g["n_units"] = out["n_units"]
    g["n_pairs"] = out["n_pairs"]
    g["T_E_point"] = float(out["T_E"].estimate)
    # design 8.4.2 condition 3 (revision 6): a PERCENTILE interval never authorises the
    # gate. BCa is what the condition names; when the acceleration cannot be computed
    # the percentile interval is reported descriptively and the gate fails.
    method = str(g.get("ci_method") or "")
    g["percentile_ci_low"] = getattr(out["T_E"], "percentile_ci", (None, None))[0]
    g["percentile_ci_high"] = getattr(out["T_E"], "percentile_ci", (None, None))[1]
    if g.get("passes") and not method.startswith("BCa"):
        g["passes"] = False
        g["reason"] = ("bca_unavailable_percentile_only: design 8.4.2 condition 3 "
                       f"requires a BCa interval; `{method}` is reported descriptively "
                       "only")
    # design 8.4.2 condition 5 (revision 6)
    if g.get("passes") and int(g["n_units"]) < MIN_BOOTSTRAP_UNITS:
        g["passes"] = False
        g["reason"] = (f"n_units = {g['n_units']} < {MIN_BOOTSTRAP_UNITS}: design "
                       "8.4.2 condition 5 -- too few resampling units for a BCa "
                       "interval to be trustworthy")
    return g


def _pooled_gate(ds: str, control: str, man: dict, setting: str, bundle, root: Path,
                 df, tol: float, log) -> dict:
    """design 8.4.2 condition 5 + § 7.1: the gate is decided on the bootstrap POOLED
    OVER FOLDS, not per fold.

    § 7.1 pools the per-pair predictions of the folds and resamples units once. The
    designer verified that the A5 `E(k)` unit sets are disjoint across folds (the
    parent folds are grouped on the entity), so pooling cannot count an entity twice;
    per-fold `n_units` is far below 30 for every control (Davis C1: 14/14/14) while the
    pooled counts are 42 / 136 / 226 / 1220. Per-fold `nu` / `delta` stay descriptive
    (they are needed for the § 8.2.2 identity check); only the pooled interval decides.
    """
    Es, cold_p, warm_p, full_p, units = [], [], [], [], []
    cold_regime = parent_regime_key(control)
    g_all = (bundle.drug_groups if control == "C1" else bundle.target_groups)
    for fentry in man["folds"]:
        k = int(fentry["fold"])
        E = np.asarray(fentry["eval_pairs"], dtype=np.int64)

        def pick(regime_, arm_=None):
            sel = df.filter((pl.col("dataset") == ds) & (pl.col("regime") == regime_)
                            & (pl.col("fold") == k) & (pl.col("setting") == setting)
                            & (pl.col("split") == "test"))
            if arm_ is not None:
                sel = sel.filter(pl.col("arm") == arm_)
            return None if sel.is_empty() else sel.row(0, named=True)

        src = fentry["arms"]["cold"]["source"]
        cold = pick(f"a5-{control}", "cold") if src == "train" else pick(cold_regime)
        warm, full = pick(f"a5-{control}", "warm"), pick("random")
        if not (cold and warm and full):
            continue
        Es.append(E)
        cold_p.append(_preds_on(root / cold["run_dir"], E))
        warm_p.append(_preds_on(root / warm["run_dir"], E))
        full_p.append(_preds_on(root / full["run_dir"], E))
        units.append(g_all[E])
    if not Es:
        return {"passes": False, "reason": "no complete fold-cell available for the "
                                           "pooled inference", "n_units": 0}
    E_all = np.concatenate(Es)
    u_all = np.concatenate(units)
    per_fold_units = [int(np.unique(u).size) for u in units]
    pooled_units = int(np.unique(u_all).size)
    if pooled_units != sum(per_fold_units):
        log.warning("the pooled unit count (%d) differs from the sum over folds (%s): "
                    "an entity appears in more than one fold's E(k)", pooled_units,
                    per_fold_units)
    try:
        import stats as S

        out = S.a5_fold_inference(bundle.y[E_all].astype(np.float64),
                                  np.concatenate(cold_p), np.concatenate(warm_p),
                                  np.concatenate(full_p), u_all, alpha=0.05)
    except Exception as exc:
        return {"passes": False, "reason": f"the pooled T_E bootstrap failed: {exc!r}",
                "n_units": pooled_units}
    g = dict(out["t_e_gate"])
    g.update({"n_units": out["n_units"], "n_pairs": out["n_pairs"],
              "T_E_point": float(out["T_E"].estimate),
              "identity_residual_point": out["identity_residual_point"],
              "identity_residual_max_replicate": out["identity_residual_max_replicate"],
              "per_fold_units": per_fold_units,
              "units_disjoint_across_folds": pooled_units == sum(per_fold_units),
              "scope": "pooled_over_folds"})
    method = str(g.get("ci_method") or "")
    pc = getattr(out["T_E"], "percentile_ci", (None, None))
    g["percentile_ci_low"], g["percentile_ci_high"] = pc[0], pc[1]
    # design 8.4.2, the companion REPORTING flag of condition 6: delta's own interval
    # from the same pooled resample stream. It never changes `passes` -- an interval
    # touching 0 annotates the share, it does not withhold it (only the SIGN of the
    # point estimate withholds, which `decompose` decides).
    g["delta_point"] = float(out["delta"].estimate)
    g["delta_ci_low"] = float(out["delta"].ci_low)
    g["delta_ci_high"] = float(out["delta"].ci_high)
    g["delta_ci_method"] = out["delta"].ci_method
    g["nu_point"] = float(out["nu"].estimate)
    g["nu_ci_low"] = float(out["nu"].ci_low)
    g["nu_ci_high"] = float(out["nu"].ci_high)
    g["nu_ci_method"] = out["nu"].ci_method
    if g.get("passes") and not method.startswith("BCa"):
        g["passes"] = False
        g["reason"] = ("bca_unavailable_percentile_only: design 8.4.2 condition 3 "
                       f"requires a BCa interval; `{method}` is descriptive only")
    if g.get("passes") and int(g["n_units"]) < MIN_BOOTSTRAP_UNITS:
        g["passes"] = False
        g["reason"] = (f"pooled n_units = {g['n_units']} < {MIN_BOOTSTRAP_UNITS}: "
                       "design 8.4.2 condition 5")
    # audit A4-M3: this was published and logged as a warning but did not affect
    # `passes`. A warning in the log of an unattended 28-hour batch is not a gate: if an
    # entity appeared in two folds' E(k) the pooled bootstrap would resample it as two
    # independent units and the interval would be too narrow.
    if g.get("passes") and not g.get("units_disjoint_across_folds", True):
        g["passes"] = False
        g["reason"] = (
            f"the pooled resampling units are NOT disjoint across folds "
            f"({g['n_units']} pooled vs {sum(g.get('per_fold_units') or [])} summed): "
            "an entity would be resampled as several independent units, so the "
            "interval cannot be trusted (design 7.1 step 2)")
    return g


def _params_of(run_dir: Path) -> dict:
    """The resolved hyperparameters of a finished run, from its config.json."""
    cfg = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    return dict(cfg.get("params") or {})


def _mse_on(run_dir: Path, pair_ids: np.ndarray, y_lookup: np.ndarray) -> float:
    """MSE restricted to `pair_ids`, read from a saved predictions.parquet."""
    p = Path(run_dir) / "predictions.parquet"
    df = (pl.read_parquet(p)
          .filter(pl.col("split") == "test")
          .filter(pl.col("pair_id").is_in(pair_ids.tolist())))
    got = set(df["pair_id"].to_list())
    if got != set(pair_ids.tolist()) or df.height != pair_ids.size:
        raise SystemExit(
            f"ABORT: {p} covers {df.height} rows / {len(got)} distinct pair_ids of the "
            f"{pair_ids.size} evaluation pairs -- the arms are not scored on the same "
            "set (design 8.2.1 property 1)")
    y = df["y"].to_numpy().astype(np.float64)
    f = df["y_pred"].to_numpy().astype(np.float64)
    assert np.allclose(y, y_lookup[df["pair_id"].to_numpy()]), "label mismatch"
    return float(np.mean((f - y) ** 2))


# --------------------------------------------- design 8.4.1 G5 cell-level vocabulary
# design 8.4.2 condition 2 (as re-worded in revision 8, J2) is a CELL-level existence
# check expressed in design 8.4.1's granularity vocabulary (G5, harmonised by J4):
#   flagged              = a per-FOLD fact decided at run time by train.py
#   minority-flagged     = 1 .. floor(n/2) folds flagged -> the cell PUBLISHES a mean,
#                          so there is a published collapse to decompose; the flag
#                          sentence travels with every nu / delta / nu_share from it
#   majority-quarantined = k > floor(n/2)                -> the cell publishes NO mean
# Only the last one blocks anything. "Any flagged fold" is explicitly NOT the trigger:
# an `.any()` reading is stricter than the design, imports VALIDATION-fold flags as a
# fold-level veto (error class A3-C3 -- judging an arm on a set it is not scored on),
# and is not even commensurable across the parent's n = 5 folds and the A5 row's
# n_folds = 3. The fold-level protection this decomposition needs is condition 1, on
# E(k).
CELL_STATUS_ABSENT = "absent"


def _cell_status(sub: pl.DataFrame, label: str) -> dict:
    """design 8.4.1 G5 applied to ONE cell, delegating the arithmetic to
    `aggregate.quarantine` so the A5 gate and the main table cannot disagree about
    what "majority-quarantined" means (the class of defect A3-C3 belonged to).

    `sub` must already be the rows of a single cell (one row per fold). The cell key
    columns are normalised to one constant value before the call so that a cell
    assembled from more than one `regime` (the mixed COLD-arm-source case) is still
    judged as a single cell over its own `n_folds`.
    """
    out = {"label": label, "status": CELL_STATUS_ABSENT, "n_folds": 0,
           "n_folds_flagged": 0, "flagged_folds": [], "majority_quarantined": False,
           "minority_flagged": False, "flag_sentence": None}
    if sub.is_empty():
        return out
    one = sub.with_columns(pl.lit("_cell").alias("regime"), pl.lit("_cell").alias("arm"))
    ok, _bad = agg.quarantine(one)
    n = int(sub.height)
    flagged = sorted(int(f) for f in sub.filter(
        pl.col("training_failure").fill_null(False))["fold"].to_list())
    majority = ok.is_empty()          # quarantine() drops a majority cell as a whole
    status = ("clean" if not flagged
              else "quarantined_majority" if majority else "flagged_minority")
    if not ok.is_empty() and "quarantine_status" in ok.columns:
        got = set(ok["quarantine_status"].to_list())
        assert got == {status}, (f"8.4.1 G5 disagreement on {label}: {got} vs {status}")
    out.update({
        "status": status, "n_folds": n, "n_folds_flagged": len(flagged),
        "flagged_folds": flagged, "majority_quarantined": bool(majority),
        "minority_flagged": bool(flagged and not majority),
        # design 8.4.2 condition 2 (a): the sentence a minority-flagged parent forces
        # into EVERY table cell, caption and sentence that shows this row's nu_share
        "flag_sentence": (None if not flagged else
                          f"{len(flagged)} of {n} folds did not beat the training mean "
                          f"on validation (folds "
                          f"{', '.join(str(f) for f in flagged)})"),
    })
    return out


def _cell_rows(df: pl.DataFrame, dataset: str, regime: str, setting: str,
               arm: str | None = None,
               folds: list[int] | None = None) -> pl.DataFrame:
    """The `split == "test"` rows of one (dataset, regime, arm, setting) cell."""
    sub = df.filter((pl.col("dataset") == dataset) & (pl.col("regime") == regime)
                    & (pl.col("setting") == setting) & (pl.col("split") == "test"))
    sub = sub.filter(pl.col("arm").is_null() if arm is None
                     else (pl.col("arm") == arm))
    if folds is not None:
        sub = sub.filter(pl.col("fold").is_in([int(f) for f in folds]))
    return sub


def parent_cold_cell_status(df: pl.DataFrame, dataset: str, cold_regime: str,
                            setting: str) -> dict:
    """design 8.4.2 condition 2 clause (a): the PARENT main-grid cold cell, over all
    of its folds. Clause (a) is satisfied unless the cell is majority-quarantined."""
    return _cell_status(_cell_rows(df, dataset, cold_regime, setting),
                        f"{dataset}/{cold_regime} {setting} (parent cold cell)")


def a5_cold_arm_cell_status(df: pl.DataFrame, dataset: str, control: str, man: dict,
                            setting: str) -> dict:
    """design 8.4.2 condition 2 clause (b): the A5 COLD arm's OWN cell, judged by the
    same granularity rule over its own `n_folds` A5 folds.

    Where the arm is retrained at `N*` (Davis) those runs are `a5-<control>` / arm
    `cold`; where the arm reuses the main-grid cold run (KIBA) the cell is the
    main-grid cold cell RESTRICTED to the A5 fold ids -- never its five parent folds,
    which is the incommensurability clause (b) exists to avoid.
    """
    cold_regime = parent_regime_key(control)
    parts = []
    for fentry in man["folds"]:
        k = int(fentry["fold"])
        if fentry["arms"]["cold"]["source"] == "train":
            parts.append(_cell_rows(df, dataset, f"a5-{control}", setting,
                                    arm="cold", folds=[k]))
        else:
            parts.append(_cell_rows(df, dataset, cold_regime, setting, folds=[k]))
    parts = [p for p in parts if not p.is_empty()]
    sub = pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()
    return _cell_status(sub, f"{dataset}/a5-{control} cold {setting} (A5 COLD arm cell)")


# design 8.4.2 "Gate -- six conditions as of revision 8". Enumerated here so the count
# is a fact of the code (and of every row of the CSV), not a sentence in a docstring.
NU_SHARE_GATE_CONDITIONS = (
    "1 every arm beats its own constant predictor on E(k) by the 8.4.1 margin",
    "2 (a) the parent main-grid cold cell is not majority-quarantined, (b) the A5 COLD "
    "arm's own cell is not majority-quarantined, (c) no A5 arm of this row is flagged "
    "by 8.4.1 criterion 2",
    "3 T_E is bounded away from 0 by its grouped-bootstrap BCa interval",
    "4 identity_residual < identity_tolerance",
    "5 n_units >= 30",
    "6 delta >= 0 at the point estimate (revision 8, J3)",
)


# ------------------- design 8.4.2 L6 (revision 8b): the scope of "nu and delta remain
# ------------------- meaningful", i.e. WHICH failures still print the components
#
# design 8.4.2's closing sentence ("nu and delta themselves remain meaningful and are
# still reported when condition 1 fails, but with an explicit flag") was read without a
# scope and collided with 8.4.1 required-response item 3 as harmonised by J4 ("a
# majority-quarantined cell is excluded from EVERY A5 decomposition"). Revision 8b (L6,
# audit 6 M3) rules for J4 and scopes the two clauses so their domains no longer overlap:
#
#   conditions 1, 3, 4, 5, 6 -> the quality or definedness of a QUANTITY in a cell that
#                               is itself publishable. The components are still printed,
#                               with the flag. UNCHANGED.
#   condition 2 by MAJORITY-QUARANTINE, i.e. clause (a) (the parent main-grid cold cell)
#                            or clause (b) (the A5 COLD arm's own cell)
#                            -> whether the cell EXISTS as a published result at all.
#                               `nu`, `delta` and `T_E` are withheld TOO, not only the
#                               share, and the row reports
#                               "not computable (... majority-quarantined, k of n folds)".
#
# Why, in the design's own words: `nu = mse_cold_E - mse_warm_E` has `mse_cold_E` in its
# numerator, and for a majority-quarantined cold cell that mean is withheld from the main
# table by 8.4.1 G5. Printing a difference built on a mean we refuse to publish lets the
# withheld quantity re-enter through the A5 table -- the side door clause (a) exists to
# close. Clause (c) (8.4.1 criterion 2 on an arm of THIS row) is NOT a majority-quarantine
# of a cell: it is a fold-level validity flag, so it suppresses the share only.
#
# The per-fold DIAGNOSTICS stay in results/a5_decomposition.csv (design 8.4.2 L6): the
# three arm MSEs on E(k), the three per-arm floors and floor ratios, the identity
# residual, the cell statuses, the flagged-fold lists and the run ids are all still
# written, and the withheld components are exactly recoverable from the three MSEs by any
# reader who wants them -- what is withheld is the PUBLISHED quantity, not the audit
# trail.
WITHHELD_COMPONENT_COLUMNS = (
    # the per-fold components themselves, and the ratio that is a function of them
    "T_E", "nu", "delta", "nu_over_T_E_raw",
    # the pooled components -- Table 6 prints the POOLED decomposition, and the three
    # numbers this ruling removes (davis/C1/M3_mlp nu +0.359474, delta +0.063263, T_E
    # +0.422737) are pooled ones
    "T_E_pooled_point", "nu_pooled_point", "delta_pooled_point",
    "nu_over_T_E_pooled_raw",
    # and their intervals: an interval printed for a withheld quantity IS that quantity
    "T_E_ci_low", "T_E_ci_high",
    "T_E_percentile_ci_low", "T_E_percentile_ci_high",
    "nu_ci_low", "nu_ci_high", "delta_ci_low", "delta_ci_high",
)


def _components_withheld_verdict(p_cell: dict, c_cell: dict,
                                 cold_regime: str) -> tuple[list[str], str | None]:
    """design 8.4.2 L6: the condition-2 majority-quarantine verdict for ONE row.

    Returns the failing clause codes and the declared not-computable sentence. The
    phrasing is the design's (`not computable (A5 COLD arm majority-quarantined, k of n
    folds)`); clause (a) names the parent cell instead, because the design states the
    sentence only for the COLD-arm case and naming the wrong cell would be a false
    statement about which cell was quarantined.
    """
    codes, parts = [], []
    if p_cell["majority_quarantined"]:
        codes.append("2a")
        parts.append(f"not computable (parent main-grid {cold_regime} cell "
                     f"majority-quarantined, {p_cell['n_folds_flagged']} of "
                     f"{p_cell['n_folds']} folds)")
    if c_cell["majority_quarantined"]:
        codes.append("2b")
        parts.append("not computable (A5 COLD arm majority-quarantined, "
                     f"{c_cell['n_folds_flagged']} of {c_cell['n_folds']} folds)")
    return codes, ("; ".join(parts) if parts else None)


def _withhold_components(rows: list[dict], log) -> None:
    """design 8.4.2 L6: null the component columns of every row whose condition 2 fails
    by majority-quarantine.

    Run AFTER `_apply_pooled_gate_verdict`, so that the pooled verdict is still decided
    on the real numbers and its suppression reason stays the informative one rather than
    degrading to "pooled_inference_unavailable".
    """
    for r in rows:
        if not r["components_withheld"]:
            continue
        for col in WITHHELD_COMPONENT_COLUMNS:
            if col in r:
                r[col] = None
        log.info("components WITHHELD for %s/%s/f%s/%s: %s",
                 r["dataset"], r["control"], r["fold"], r["setting"],
                 r["components_withheld_reason"])


def _apply_pooled_gate_verdict(rows: list[dict], log) -> None:
    """design 8.4.2 condition 6 on the POOLED row, not only on the per-fold ones.

    The share the paper actually prints per `(dataset, control, setting)` is the pooled
    one -- `nu` and `delta` pooled over the three A5 folds, which is the level § 7.1
    and § 8.4.2 condition 5 put the inference at -- and the design states condition 6
    "is evaluated on **all 16** pooled rows rather than on the two where it bites".
    The verdict is therefore written into every row of the cell as well, so the pooled
    number cannot be re-derived from the CSV without its suppression reason:

      * `delta < 0` pooled      -> the pooled ratio is not a share (condition 6);
      * any constituent per-fold row suppressed for a condition OTHER than 6 -> the
        pooled quantity is built out of folds that are not decomposable, so it is not
        decomposable either (and the surviving folds may not be averaged -- § 8.4.1
        forbids averaging survivors).
    """
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault((r["dataset"], r["control"], r["setting"]), []).append(r)
    for (ds, control, setting), rs in cells.items():
        T0 = rs[0].get("T_E_pooled_point")
        nu0 = rs[0].get("nu_pooled_point")
        d0 = rs[0].get("delta_pooled_point")
        reasons = []
        if T0 is None or nu0 is None or d0 is None or abs(float(T0)) <= 1e-12:
            reasons.append("pooled_inference_unavailable: the pooled bootstrap did not "
                           "produce nu, delta and a non-zero T_E for this cell")
        elif float(d0) < 0.0:
            reasons.append(
                "(6) delta_negative_share_not_defined: the POOLED delta = "
                f"{float(d0):.6f} < 0, so pooled nu ({float(nu0):.6f}) exceeds pooled "
                f"T_E ({float(T0):.6f}) and the pooled ratio "
                f"{float(nu0) / float(T0):.6f} has a negative complement -- it is not a "
                "share (design 8.4.2 condition 6)")
        blocked = sorted({c for r in rs for c in (r["nu_share_suppressed_codes"] or
                                                  "").split(";") if c and c != "6"})
        if blocked:
            reasons.append(
                "per-fold condition(s) " + ",".join(blocked) + " failed on "
                f"{sum(1 for r in rs if r['nu_share_suppressed_codes'])} of {len(rs)} "
                "folds of this cell, so the pooled share is built out of folds that "
                "are not decomposable (and design 8.4.1 forbids averaging the "
                "survivors)")
        share = (None if reasons else float(nu0) / float(T0))
        for r in rs:
            r["nu_share_pooled"] = share
            r["nu_share_pooled_suppressed_reason"] = (" ; ".join(reasons) if reasons
                                                      else None)
            r["pooled_delta_negative"] = (None if d0 is None else bool(float(d0) < 0.0))
            r["nu_over_T_E_pooled_raw"] = (
                None if (T0 is None or nu0 is None or abs(float(T0)) <= 1e-12)
                else float(nu0) / float(T0))
        if reasons:
            log.info("POOLED nu_share suppressed for %s/%s/%s (raw pooled ratio %s): %s",
                     ds, control, setting, rs[0]["nu_over_T_E_pooled_raw"],
                     " ; ".join(reasons))


def decompose(a5cfg: dict, datasets: list[str], run_root: Path | None = None,
              splits_dir: Path | None = None, out_csv: Path | None = None,
              include_verify: bool = False) -> pl.DataFrame:
    """results/a5_decomposition.csv exactly as design 8.5.5 specifies.

    The nu_share gate has SIX conditions as of design revision 8
    (`NU_SHARE_GATE_CONDITIONS`): condition 2 is the three-clause cell-level check of
    J2 and condition 6 is J3's `delta >= 0`.
    """
    log = utils.get_logger("a5.decompose")
    df = agg.collect_runs(run_root, include_verify=include_verify)
    if df.is_empty():
        raise SystemExit("no runs found -- nothing to decompose")
    tol = float(a5cfg.get("identity_tolerance", 1e-9))
    settings = [a5cfg["settings_map"][s] for s in a5cfg["settings"]]
    rows = []
    for ds in datasets:
        b = datamod.load_bundle(ds)
        cells = M.cell_keys(b.drug_groups, b.target_groups)
        for control in a5cfg["controls"]:
            regime = f"a5-{control}"
            try:
                man = datamod.read_manifest(ds, regime, splits_dir)
            except FileNotFoundError:
                log.warning("%s/%s manifest missing -- skipped", ds, regime)
                continue
            cold_regime = parent_regime_key(control)
            root0 = Path(run_root or repo_path("runs"))
            # design 8.4.2 conditions 3 and 5 are decided ONCE per (dataset, control,
            # setting) on the bootstrap pooled over folds (section 7.1), because the
            # per-fold unit counts are far below the 30-unit floor
            pooled = {s: _pooled_gate(ds, control, man, s, b, root0, df, tol, log)
                      for s in settings}
            # design 8.4.2 condition 2, clauses (a) and (b) (re-worded in revision 8,
            # J2): BOTH are cell-level checks under 8.4.1's granularity rule, and both
            # bind only at "majority-quarantined". A minority-flagged cell SATISFIES
            # them -- it publishes a mean, so there is a published collapse to
            # decompose -- and carries its flag sentence into every caption instead.
            parent_cell = {s: parent_cold_cell_status(df, ds, cold_regime, s)
                           for s in settings}
            cold_arm_cell = {s: a5_cold_arm_cell_status(df, ds, control, man, s)
                             for s in settings}
            for fentry in man["folds"]:
                k = int(fentry["fold"])
                E = np.asarray(fentry["eval_pairs"], dtype=np.int64)
                for setting in settings:
                    def pick(regime_, arm_=None, fold_=k):
                        sel = df.filter((pl.col("dataset") == ds)
                                        & (pl.col("regime") == regime_)
                                        & (pl.col("fold") == fold_)
                                        & (pl.col("setting") == setting)
                                        & (pl.col("split") == "test"))
                        if arm_ is not None:
                            sel = sel.filter(pl.col("arm") == arm_)
                        return None if sel.is_empty() else sel.row(0, named=True)

                    warm = pick(regime, "warm")
                    cold_src = fentry["arms"]["cold"]["source"]
                    cold = (pick(regime, "cold") if cold_src == "train"
                            else pick(cold_regime))
                    # design 8.2.2 reconciliation row: this MUST be the MSE on the
                    # parent cold fold's FULL test block, so it is always taken from
                    # the main-grid cold run -- never from the matched arm, whose only
                    # evaluated set is E(k) itself (that bug made the column duplicate
                    # mse_cold_E on every Davis row).
                    cold_main = pick(cold_regime)
                    full = pick("random")
                    if not (warm and cold and full):
                        log.info("incomplete arms for %s/%s/f%d/%s -- row skipped "
                                 "(warm=%s cold=%s full=%s)", ds, control, k, setting,
                                 bool(warm), bool(cold), bool(full))
                        continue
                    root = Path(run_root or repo_path("runs"))
                    m_cold = _mse_on(root / cold["run_dir"], E, b.y)
                    m_warm = _mse_on(root / warm["run_dir"], E, b.y)
                    m_full = _mse_on(root / full["run_dir"], E, b.y)
                    # design 8.2.3: the one row that makes nu interpretable is
                    # "hyperparameters identical". A difference between the arms is
                    # loaded straight into nu and the identity would still hold, so no
                    # other assertion can catch it (audit C3 part 3).
                    p_cold = _params_of(root / cold["run_dir"])
                    p_warm = _params_of(root / warm["run_dir"])
                    if p_cold != p_warm:
                        raise SystemExit(
                            "ABORT: the COLD and WARM arms of "
                            f"{ds}/{control}/f{k}/{setting} were trained with "
                            f"different hyperparameters.\ncold={p_cold}\nwarm={p_warm}\n"
                            "design 8.2.3 requires them identical; nu would otherwise "
                            "absorb a hyperparameter difference invisibly.")
                    m_cold_full = (float(cold_main["mse"]) if cold_main else None)
                    if (m_cold_full is not None and cold_src == "train"
                            and abs(m_cold_full - m_cold) < 1e-12):
                        raise SystemExit(
                            "ABORT: the reconciliation column equals mse_cold_E to "
                            f"machine precision for {ds}/{control}/f{k}/{setting}. The "
                            "reconciliation value must come from the main-grid cold run "
                            "scored on the FULL cold test block (design 8.2.2).")
                    T_E = m_cold - m_full
                    nu = m_cold - m_warm
                    delta = m_warm - m_full
                    resid = abs(nu + delta - T_E)
                    ref = M.reference_levels(b.y[E], cells[E], b.y[
                        np.asarray(fentry["arms"]["warm"]["train_pairs"], dtype=np.int64)])
                    # design 8.4.2 (revision 4, E7): nu_share is SUPPRESSED unless
                    # every arm beats the constant predictor on E(k). In the
                    # verification runs the COLD arm scored 1.1684 against a floor of
                    # 1.1032, so the published nu_share = 0.8696 was the difference
                    # between a model that fails to beat the mean and one that does --
                    # a training-failure artefact, not a novelty effect.
                    # ---- design 8.4.2: nu_share is published ONLY if ALL SIX
                    # conditions hold (six as of revision 8: J2 split condition 2 into
                    # the three cell-level clauses below and J3 added condition 6,
                    # `delta >= 0`). The enumeration is `NU_SHARE_GATE_CONDITIONS` and
                    # the count travels into every row of the CSV.
                    # audit A4-M1: THREE arms, THREE floors. design 8.4.2 condition 1
                    # says `y_hat = mean(y_train)` *of the arm being judged*, and the
                    # three arms have different training sets by construction (COLD:
                    # the parent cold fold's pairs, subsampled to N*; WARM: S(k) plus
                    # fillers; FULL: the parent random fold). One shared floor made the
                    # COLD ratio wrong by +1.2 % on a gate whose margin is 1 %, i.e. it
                    # could flip condition 1 for an arm near the threshold -- the exact
                    # case the gate exists to decide. The wrong numbers were also
                    # printed verbatim into nu_share_suppressed_reason.
                    arm_train = {
                        "cold": (np.asarray(fentry["arms"]["cold"]["train_pairs"],
                                            dtype=np.int64)
                                 if fentry["arms"]["cold"]["train_pairs"] is not None
                                 else datamod.load_fold(ds, cold_regime, k,
                                                        splits_dir).train),
                        "warm": np.asarray(fentry["arms"]["warm"]["train_pairs"],
                                           dtype=np.int64),
                        "full": datamod.load_fold(ds, "random", k, splits_dir).train,
                    }
                    floors = {a: float(np.mean((b.y[E] - b.y[tr].mean()) ** 2))
                              for a, tr in arm_train.items()}
                    # design 8.4.2 condition 1 (revision 6): the SAME 1 % margin as
                    # 8.4.1, so the two gates cannot disagree about "beats the floor"
                    margin = float(CFG["evaluation"].get("quarantine_margin_frac", 0.0))
                    mses = {"cold": m_cold, "warm": m_warm, "full": m_full}
                    thresholds = {a: floors[a] * (1.0 - margin) for a in floors}
                    beats = {a: mses[a] < thresholds[a] for a in floors}
                    ratios = {a: mses[a] / floors[a] for a in floors}
                    all_beat = all(beats.values())
                    # condition 2 clause (c): no A5 arm of THIS row is flagged by
                    # 8.4.1 criterion 2 (best_epoch == 1 with the training loss still
                    # falling). This one IS fold-level: it depends on no distributional
                    # match, so it is valid for every arm including WARM.
                    crit2 = [a for a, r in (("cold", cold), ("warm", warm),
                                            ("full", full))
                             if bool(r.get("training_failure"))
                             and "best_epoch_is_first" in str(
                                 r.get("training_failure_reasons") or "")]
                    p_cell = parent_cell[setting]
                    c_cell = cold_arm_cell[setting]
                    quarantined = crit2
                    # design 8.4.2 condition 3 is a grouped-bootstrap interval on T_E,
                    # NOT the existence of a file. Checking `src/stats.py.is_file()`
                    # (as this did) opened the gate the moment the module was committed
                    # and would have published nu_share with no inference behind it.
                    gate = pooled.get(setting) or {"passes": False,
                                                   "reason": "no pooled inference"}
                    unmet, codes = [], []
                    if not all_beat:
                        codes.append("1")
                        unmet.append(
                            "(1) arm(s) " + ",".join(a for a, v in beats.items() if not v)
                            + f" do not beat their own constant predictor on E(k) by "
                              f"the {margin:.0%} margin ("
                            + "; ".join(
                                f"{a}: mse {mses[a]:.6f} vs floor {floors[a]:.6f} "
                                f"(threshold {thresholds[a]:.6f}, ratio {ratios[a]:.6f})"
                                for a in ("cold", "warm", "full")) + ")")
                    if p_cell["majority_quarantined"]:
                        codes.append("2a")
                        unmet.append(
                            f"(2a) the parent main-grid {cold_regime} cell of "
                            f"{ds}/{setting} is MAJORITY-quarantined by design 8.4.1 "
                            f"({p_cell['n_folds_flagged']} of {p_cell['n_folds']} "
                            "folds flagged), so it publishes no mean and there is no "
                            "published collapse to decompose")
                    if c_cell["majority_quarantined"]:
                        codes.append("2b")
                        unmet.append(
                            f"(2b) the A5 COLD arm cell {c_cell['label']} is "
                            f"MAJORITY-quarantined by design 8.4.1 "
                            f"({c_cell['n_folds_flagged']} of {c_cell['n_folds']} "
                            "folds flagged)")
                    if crit2:
                        codes.append("2c")
                        unmet.append("(2c) arm(s) " + ",".join(crit2)
                                     + " are flagged by design 8.4.1 criterion 2 "
                                       "(best epoch 1 with the training loss still "
                                       "falling)")
                    if not gate["passes"]:
                        codes.append("3/5")
                        unmet.append("(3/5) " + str(gate.get("reason")))
                    resid_repl = gate.get("identity_residual_max_replicate")
                    # the identity must hold for EVERY bootstrap replicate, not only at
                    # the point estimate: a point-only check passes even if each
                    # statistic used a separate resample stream
                    worst_resid = max([resid] + [r for r in (resid_repl,)
                                                 if r is not None and r == r])
                    if not worst_resid < tol:
                        codes.append("4")
                        unmet.append(
                            f"(4) identity_residual {worst_resid:.3e} >= {tol:.0e} "
                            f"(point {resid:.3e}, worst replicate {resid_repl})")
                    if abs(T_E) <= 1e-6:
                        codes.append("T_E_zero")
                        unmet.append("T_E is not bounded away from 0 (design 8.2.2)")
                    # design 8.4.2 condition 6 (new in revision 8, J3): where delta < 0
                    # the WARM arm scored WORSE than the FULL arm on the same E(k), so
                    # nu > T_E, the ratio exceeds 1 and its complement is negative -- it
                    # is not a share of anything. The trigger is a SIGN, not a
                    # magnitude. nu, delta, T_E and the RAW ratio are still published in
                    # absolute units (`nu_over_T_E_raw` below); only reading the ratio
                    # as a percentage is withheld.
                    raw_ratio = (None if abs(T_E) <= 0.0 else nu / T_E)
                    if delta < 0.0:
                        codes.append("6")
                        unmet.append(
                            "(6) delta_negative_share_not_defined: delta = "
                            f"{delta:.6f} < 0, so nu ({nu:.6f}) exceeds T_E "
                            f"({T_E:.6f}) and the raw ratio "
                            f"{'n/a' if raw_ratio is None else format(raw_ratio, '.6f')}"
                            " has a negative complement -- it is not a share "
                            "(design 8.4.2 condition 6)")
                    # the companion flag of condition 6 does NOT suppress (design
                    # 8.4.2: a point ratio above 1 is undefined as a share, an interval
                    # touching 0 is uncertainty about the complement -- the first
                    # removes the number, the second annotates it)
                    d_lo, d_hi = gate.get("delta_ci_low"), gate.get("delta_ci_high")
                    delta_ci_zero = (d_lo is not None and d_hi is not None
                                     and float(d_lo) <= 0.0 <= float(d_hi))
                    delta_note = (
                        None if not delta_ci_zero else
                        f"the complement of this share is not measurably positive: "
                        f"delta = {gate.get('delta_point')} with "
                        f"{gate.get('delta_ci_method')} interval "
                        f"[{d_lo}, {d_hi}], which contains 0 (design 8.4.2, the "
                        "companion reporting flag of condition 6)")
                    nu_share = None if unmet else nu / T_E
                    suppressed = None if not unmet else " ; ".join(unmet)
                    # design 8.4.2 L6: condition 2 failing by MAJORITY-QUARANTINE
                    # (clause (a) or (b)) withholds the components too, not only the
                    # share. Decided here; applied to the columns by
                    # `_withhold_components` after the pooled verdict.
                    withheld_codes, withheld_reason = _components_withheld_verdict(
                        p_cell, c_cell, cold_regime)
                    # the flag sentences a published nu_share must carry (design 8.4.2
                    # condition 2 (a) / 8.4.1 required-response item 3, J4)
                    flag_sentences = [s for s in (
                        (None if not p_cell["flag_sentence"] else
                         f"parent cold cell {p_cell['label']}: "
                         f"{p_cell['flag_sentence']}"),
                        (None if not c_cell["flag_sentence"] else
                         f"A5 COLD arm cell {c_cell['label']}: "
                         f"{c_cell['flag_sentence']}"),
                        delta_note) if s]
                    if unmet:
                        log.info("nu_share suppressed for %s/%s/f%d/%s: %s",
                                 ds, control, k, setting, suppressed)
                    elif flag_sentences:
                        log.info("nu_share published WITH a mandatory note for "
                                 "%s/%s/f%d/%s: %s", ds, control, k, setting,
                                 " | ".join(flag_sentences))
                    rows.append({
                        "dataset": ds, "control": control, "fold": k, "setting": setting,
                        "mse_cold_E": m_cold, "mse_warm_E": m_warm, "mse_full_E": m_full,
                        "T_E": T_E, "nu": nu, "delta": delta,
                        "nu_share": nu_share,
                        "nu_share_suppressed_reason": suppressed,
                        # design 8.4.2 L6 (revision 8b, audit 6 M3): the two readings of
                        # "nu and delta remain meaningful" are scoped so they no longer
                        # overlap. Condition 2 by majority-quarantine withholds the
                        # COMPONENTS as well; conditions 1/3/4/5/6 do not.
                        "components_withheld": bool(withheld_codes),
                        "components_withheld_codes": (";".join(withheld_codes)
                                                      if withheld_codes else None),
                        "components_withheld_reason": withheld_reason,
                        # the machine-readable form of the same verdict: the condition
                        # numbers that failed, in design 8.4.2's own numbering
                        "nu_share_suppressed_codes": ";".join(codes) if codes else None,
                        # design 8.4.2 condition 6: the RAW ratio is printed even when
                        # the share is withheld (it is the quantity the reader needs to
                        # see that it exceeds 1), but it is NOT a share
                        "nu_over_T_E_raw": raw_ratio,
                        "delta_negative": bool(delta < 0.0),
                        "nu_share_gate_n_conditions": len(NU_SHARE_GATE_CONDITIONS),
                        # the companion REPORTING flag (not a suppression)
                        "delta_pooled_point": gate.get("delta_point"),
                        "delta_ci_low": d_lo,
                        "delta_ci_high": d_hi,
                        "delta_ci_method": gate.get("delta_ci_method"),
                        "delta_ci_contains_zero": bool(delta_ci_zero),
                        # design 8.4.2 condition 6: "nu, delta, T_E and the raw ratio
                        # are all still printed in absolute units WITH THEIR BCa
                        # INTERVALS" -- the pooled ones, since per-fold intervals are
                        # not gate-eligible for any control
                        "nu_pooled_point": gate.get("nu_point"),
                        "nu_ci_low": gate.get("nu_ci_low"),
                        "nu_ci_high": gate.get("nu_ci_high"),
                        "nu_ci_method": gate.get("nu_ci_method"),
                        "nu_share_mandatory_note": (" | ".join(flag_sentences)
                                                    if flag_sentences else None),
                        # design 8.5.5 columns (revision 4)
                        "arm_beats_constant_on_E_cold": beats["cold"],
                        "arm_beats_constant_on_E_warm": beats["warm"],
                        "arm_beats_constant_on_E_full": beats["full"],
                        "all_arms_beat_constant_on_E": all_beat,
                        # audit A4-M1: one floor PER ARM, from that arm's own training
                        # set, named explicitly
                        "const_floor_E_cold": floors["cold"],
                        "const_floor_E_warm": floors["warm"],
                        "const_floor_E_full": floors["full"],
                        "quarantine_margin_frac": margin,
                        "floor_ratio_E_cold": ratios["cold"],
                        "floor_ratio_E_warm": ratios["warm"],
                        "floor_ratio_E_full": ratios["full"],
                        "n_train_pairs_cold": int(arm_train["cold"].size),
                        "n_train_pairs_warm": int(arm_train["warm"].size),
                        "n_train_pairs_full": int(arm_train["full"].size),
                        # design 8.4.2 condition 2 (a): MAJORITY-quarantined and nothing
                        # else. A minority-flagged parent satisfies the clause, and the
                        # fields a table generator needs for its mandatory flag sentence
                        # are emitted beside the boolean rather than only the boolean.
                        "parent_cold_cell_quarantined": bool(
                            p_cell["majority_quarantined"]),
                        "parent_cold_cell_status": p_cell["status"],
                        "parent_cold_cell_n_folds": p_cell["n_folds"],
                        "parent_cold_cell_n_folds_flagged": p_cell["n_folds_flagged"],
                        "parent_cold_cell_flagged_folds": ",".join(
                            str(f) for f in p_cell["flagged_folds"]),
                        "parent_cold_cell_minority_flagged": bool(
                            p_cell["minority_flagged"]),
                        "parent_cold_cell_flag_sentence": p_cell["flag_sentence"],
                        # design 8.4.2 condition 2 (b): the A5 COLD arm's OWN cell,
                        # judged over its own n_folds by the same granularity rule
                        "a5_cold_arm_cell_quarantined": bool(
                            c_cell["majority_quarantined"]),
                        "a5_cold_arm_cell_status": c_cell["status"],
                        "a5_cold_arm_cell_n_folds": c_cell["n_folds"],
                        "a5_cold_arm_cell_n_folds_flagged": c_cell["n_folds_flagged"],
                        "a5_cold_arm_cell_flagged_folds": ",".join(
                            str(f) for f in c_cell["flagged_folds"]),
                        "a5_cold_arm_cell_minority_flagged": bool(
                            c_cell["minority_flagged"]),
                        "a5_cold_arm_cell_flag_sentence": c_cell["flag_sentence"],
                        "condition2_passes": bool(
                            not p_cell["majority_quarantined"]
                            and not c_cell["majority_quarantined"] and not crit2),
                        "arms_flagged_criterion2": ";".join(crit2),
                        "arms_quarantined_8_4_1": ";".join(quarantined),
                        # design 8.4.2 conditions 3 and 5, from the POOLED bootstrap
                        "T_E_ci_low": gate.get("ci_low"),
                        "T_E_ci_high": gate.get("ci_high"),
                        "T_E_ci_method": gate.get("ci_method"),
                        "T_E_percentile_ci_low": gate.get("percentile_ci_low"),
                        "T_E_percentile_ci_high": gate.get("percentile_ci_high"),
                        "T_E_pooled_point": gate.get("T_E_point"),
                        "T_E_gate_passes": bool(gate.get("passes")),
                        "T_E_gate_scope": gate.get("scope", "pooled_over_folds"),
                        "n_bootstrap_units": gate.get("n_units"),
                        "n_bootstrap_units_per_fold": str(gate.get("per_fold_units")),
                        "units_disjoint_across_folds": gate.get(
                            "units_disjoint_across_folds"),
                        "n_bootstrap_pairs": gate.get("n_pairs"),
                        "identity_residual": resid,
                        "identity_residual_max_replicate": resid_repl,
                        "n_eval": int(E.size),
                        "matched_train_pairs": int(fentry["matched_train_pair_count"]),
                        "deficit_frac": float(fentry["matching"]["deficit_frac"]),
                        "cold_arm_source": cold_src,
                        # reconciliation (design 8.2.2): always the main-grid cold run
                        # on the FULL cold test block. On Davis that run is NOT the
                        # matched arm (it trains on N_parent rather than N*), which the
                        # table caption must state.
                        "mse_cold_full_test": m_cold_full,
                        "mse_cold_full_test_run_id": (cold_main["run_id"] if cold_main
                                                      else None),
                        "mse_cold_full_test_is_matched_arm": False,
                        "eval_frac_of_cold_test": float(
                            fentry["reconciliation"]["eval_frac_of_cold_test"]),
                        "params_identical_cold_warm": True,
                        "params_cold_warm": json.dumps(p_warm, sort_keys=True),
                        # design 11.0: the two mandatory reference columns, recomputed
                        # on E(k) because E(k) is a subset of the fold
                        "const_floor_mse_E": ref["const_predictor_mse"],
                        "noise_floor_mse_E": ref["noise_floor"]["mse_floor"],
                        "ci_ceiling_E": ref["ci_ceiling"]["ci_ceiling"],
                        "run_id_cold": cold["run_id"], "run_id_warm": warm["run_id"],
                        "run_id_full": full["run_id"],
                    })
    _apply_pooled_gate_verdict(rows, log)
    # design 8.4.2 L6: LAST, so the pooled verdict above is still decided on the real
    # numbers (nulling them first would degrade its reason to
    # "pooled_inference_unavailable" and lose the condition that actually bit)
    _withhold_components(rows, log)
    tab = pl.DataFrame(rows)
    out = out_csv or (repo_path("results") / "a5_decomposition.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.write_csv(out)
    if not tab.is_empty() and a5cfg.get("assert_identity", True):
        worst = float(tab["identity_residual"].max())
        if worst > tol:
            raise SystemExit(f"ABORT: identity_residual {worst:.3e} > {tol:.0e} "
                             "(design 8.5.5 / 12 hand-off 9b)")
        log.info("identity holds on all %d rows (max residual %.3e)", tab.height, worst)
    return tab


# -------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A5 control (design 8.2 rev 2 / 8.5).")
    ap.add_argument("--datasets", nargs="+", default=["davis", "kiba"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="reproduce the design 8.2.4 feasibility table; write nothing "
                         "to data/splits")
    ap.add_argument("--build", action="store_true", help="write the four manifests")
    ap.add_argument("--verify", action="store_true",
                    help="re-read the written manifests from disk and recompute the "
                         "VAL_SET_IDENTICAL / EVAL_SET_IDENTICAL flags against the "
                         "parent manifests (re-audit RM-3)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--run", action="store_true", help="execute the A5 runs")
    ap.add_argument("--decompose", action="store_true")
    ap.add_argument("--include-verify", action="store_true",
                    help="include the permanent _VERIFY pipeline-check runs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--processed-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    a = ap.parse_args(argv)

    log = utils.get_logger("a5")
    a5cfg = load_a5_config(a.config)
    if a.dry_run:
        tab = feasibility_table(a5cfg, a.datasets, a.splits_dir, log)
        with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200):
            print(tab)
        return 0
    if a.build:
        build_all(a5cfg, a.datasets, a.splits_dir, log, overwrite=a.overwrite)
    if a.verify:
        sdir = Path(a.splits_dir or repo_path("splits"))
        ok = True
        for ds in a.datasets:
            for control in a5cfg["controls"]:
                p = sdir / f"{ds}_a5-{control}_k{int(a5cfg['n_folds'])}.json"
                man = verify_written_manifest(p, a.splits_dir)
                for f in man["folds"]:
                    m = f["matching"]
                    ok &= bool(m["ALL_CHECKS_PASS"])
                    log.info("%s fold %d: VAL_SET_IDENTICAL=%s EVAL_SET_IDENTICAL=%s "
                             "EVAL_SUBSET=%s ALL_CHECKS_PASS=%s", p.name, f["fold"],
                             m["VAL_SET_IDENTICAL"], m["EVAL_SET_IDENTICAL"],
                             m["EVAL_IS_SUBSET_OF_PARENT_INTERSECTION"],
                             m["ALL_CHECKS_PASS"])
        if not ok:
            raise SystemExit("ABORT: at least one A5 fold fails verification")
        log.info("all A5 manifests verified from disk against their parents")
    if a.run:
        sel = repo_path("results") / "hpo_selected.json"
        hpo = utils.read_json(sel) if sel.is_file() else None
        run_block(a5cfg, a.datasets, a.quick, a.allow_dirty, hpo, a.splits_dir,
                  a.processed_dir, a.run_root)
    if a.decompose:
        tab = decompose(a5cfg, a.datasets, a.run_root, a.splits_dir,
                        include_verify=a.include_verify)
        print(tab.head(20))
    if not any([a.dry_run, a.build, a.verify, a.run, a.decompose]):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
