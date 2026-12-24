"""
eda.py -- exploratory figures for Davis and KIBA (design.md V5 and section 5.3).

All figures are written to experiment/results/figures/ and all numbers quoted in
experiment/data/eda.md come from this script or from data/verification.json.

Usage:
  python -I eda.py --processed-dir ... --results-dir ... [--leakage-parquet ...]
                   [--only all|ecdf|affinity|protlen|smileslen|degree|supp4]
                   [--formats png,pdf]

`--only ecdf` re-renders the design 5.3 similarity ECDF figure alone (the manuscript's
Figure 3) and `--formats pdf` writes the vector version only; together they produce
S-Fig 6 without rewriting any of the other four figures or `eda_stats.json`.

The same mechanism selects the other figures individually -- `affinity` (S-Fig 2),
`protlen` (S-Fig 4), `smileslen` (S-Fig 5), `degree` (S-Fig 3) -- and `supp4` renders
those four in one pass. Any `--only` other than `all` returns before
`results/eda_stats.json` is written, so the recorded statistics and the PNGs already
in `results/figures/` keep their provenance; the statistics a selected figure computes
are printed instead. Vector re-renders for the Elsevier 1000 dpi line-drawing rule are
therefore `--only supp4 --formats pdf`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np
import polars as pl

TRUNC = {"davis": {"prot": 1200, "smi": 85}, "kiba": {"prot": 1000, "smi": 100}}


def savefig(fig, path: Path, formats=("png",)):
    """Write one figure in each requested format; `pdf` is the vector version.

    Type 42 fonts so the vector output is editable and searchable at the typesetter,
    matching `analysis/s7_figures.py`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in formats:
        p = path.with_suffix(f".{ext}")
        fig.savefig(p, dpi=160)
        print("  figure:", p.name)
    plt.close(fig)


def similarity_ecdf(leakage_parquet, figs: Path, fmts=("png",)) -> bool:
    """Fig 5 / manuscript Figure 3 -- design 5.3 descriptive similarity ECDFs.

    Extracted from `main` unchanged so that the vector version (S-Fig 6) is rendered
    by exactly this code and cannot drift from the PNG it is the vector version of.
    """
    if not (leakage_parquet and leakage_parquet.exists()):
        print("  skipped similarity ECDF: no leakage parquet at", leakage_parquet)
        return False
    nn = pl.read_parquet(leakage_parquet)
    sides = sorted(nn["side"].unique().to_list())
    fig, axes = plt.subplots(len(sides), 2, figsize=(11, 4 * len(sides)),
                             squeeze=False)
    colors = {"random": "#d9534f", "cold-drug": "#3b7dd8",
              "cold-target": "#4a9f6e"}
    for r, side in enumerate(sides):
        for c, ds in enumerate(("davis", "kiba")):
            ax = axes[r, c]
            for reg in ("random", "cold-drug", "cold-target"):
                v = nn.filter((pl.col("side") == side) & (pl.col("dataset") == ds)
                              & (pl.col("regime") == reg))["nn_value"].to_numpy()
                if v.size == 0:
                    continue
                v = np.sort(v)
                ax.plot(v, np.arange(1, v.size + 1) / v.size,
                        label=f"{reg} (n={v.size})", color=colors[reg])
            thr = 0.5 if side == "drug" else 50.0
            ax.axvline(thr, color="#777", ls="--", lw=1,
                       label=f"threshold {thr}")
            ax.set_xlabel("nearest-neighbour ECFP4 Tanimoto" if side == "drug"
                          else "nearest-neighbour global identity (%)")
            ax.set_ylabel("ECDF over test entities")
            ax.set_title(f"{ds.upper()} - {side} side, test vs train")
            ax.legend(fontsize=7)
    savefig(fig, figs / "eda_similarity_ecdf.png", fmts)
    return True


def affinity_distribution(data, figs: Path, fmts=("png",)) -> dict:
    """Fig 1 / S-Fig 2 -- affinity distributions, censored mass highlighted.

    Extracted from `main` unchanged so that the vector version is rendered by exactly
    this code and cannot drift from the PNG it is the vector version of.
    """
    stats: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ("davis", "kiba")):
        y = data[ds]["pairs"]["y"].to_numpy()
        cens = data[ds]["pairs"]["is_censored"].to_numpy()
        bins = np.linspace(y.min(), y.max(), 80)
        if cens.any():
            ax.hist(y[~cens], bins=bins, color="#3b7dd8", label="measured")
            ax.hist(y[cens], bins=bins, color="#d9534f",
                    label=f"censored pKd = 5  (n = {int(cens.sum()):,}, "
                          f"{100*cens.mean():.1f} %)")
        else:
            ax.hist(y, bins=bins, color="#3b7dd8", label="KIBA score")
        ax.set_yscale("log")
        ax.set_xlabel("pKd" if ds == "davis" else "KIBA score")
        ax.set_ylabel("pairs (log scale)")
        ax.set_title(f"{ds.upper()}  (n = {len(y):,} pairs)")
        ax.legend(fontsize=8)
        stats[f"{ds}_y"] = {"min": float(y.min()), "max": float(y.max()),
                            "mean": float(y.mean()), "std": float(y.std()),
                            "n_censored": int(cens.sum())}
    savefig(fig, figs / "eda_affinity_distribution.png", fmts)
    return stats


def protein_length(data, figs: Path, fmts=("png",)) -> dict:
    """Fig 2 / S-Fig 4 -- protein sequence lengths + truncation line (extracted
    from `main` unchanged; see `affinity_distribution`)."""
    stats: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ("davis", "kiba")):
        L = data[ds]["targets"]["seq_len"].to_numpy()
        t = TRUNC[ds]["prot"]
        ax.hist(L, bins=50, color="#4a9f6e")
        ax.axvline(t, color="#d9534f", ls="--",
                   label=f"design truncation = {t}\n"
                         f"{100*(L>t).mean():.1f} % of targets truncated")
        ax.axvline(np.median(L), color="#333", ls=":", label=f"median = {int(np.median(L))}")
        ax.set_xlabel("protein length (residues)")
        ax.set_ylabel("targets")
        ax.set_title(f"{ds.upper()}  n = {len(L)} target IDs")
        ax.legend(fontsize=8)
        stats[f"{ds}_protlen"] = {"median": float(np.median(L)), "max": int(L.max()),
                                  "pct_truncated": round(100 * float((L > t).mean()), 2)}
    savefig(fig, figs / "eda_protein_length.png", fmts)
    return stats


def smiles_length(data, figs: Path, fmts=("png",)) -> dict:
    """Fig 3 / S-Fig 5 -- canonical SMILES lengths + truncation line (extracted
    from `main` unchanged; see `affinity_distribution`)."""
    stats: dict = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ("davis", "kiba")):
        S = np.array([len(s) for s in data[ds]["drugs"]["smiles_canonical"].to_list()])
        t = TRUNC[ds]["smi"]
        ax.hist(S, bins=50, color="#8e6bb5")
        ax.axvline(t, color="#d9534f", ls="--",
                   label=f"design truncation = {t}\n"
                         f"{100*(S>t).mean():.2f} % of drugs truncated")
        ax.set_xlabel("canonical SMILES length (characters)")
        ax.set_ylabel("drugs")
        ax.set_yscale("log")
        ax.set_title(f"{ds.upper()}  n = {len(S)} drug IDs")
        ax.legend(fontsize=8)
        stats[f"{ds}_smileslen"] = {"median": float(np.median(S)), "max": int(S.max()),
                                    "pct_truncated": round(100 * float((S > t).mean()), 3)}
    savefig(fig, figs / "eda_smiles_length.png", fmts)
    return stats


def degree_distribution(data, figs: Path, fmts=("png",)) -> dict:
    """Fig 4 / S-Fig 3 -- pairs per drug / per target (extracted from `main`
    unchanged; see `affinity_distribution`)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, ds in enumerate(("davis", "kiba")):
        dd = data[ds]["drugs"]["n_pairs"].to_numpy()
        tt = data[ds]["targets"]["n_pairs"].to_numpy()
        axes[0, col].hist(dd, bins=50, color="#3b7dd8")
        axes[0, col].set_title(f"{ds.upper()} - pairs per drug "
                               f"(min {dd.min()}, median {int(np.median(dd))}, max {dd.max()})")
        axes[0, col].set_xlabel("pairs per drug")
        axes[1, col].hist(tt, bins=50, color="#4a9f6e")
        axes[1, col].set_title(f"{ds.upper()} - pairs per target "
                               f"(min {tt.min()}, median {int(np.median(tt))}, max {tt.max()})")
        axes[1, col].set_xlabel("pairs per target")
        for r in (0, 1):
            axes[r, col].set_ylabel("count")
    savefig(fig, figs / "eda_degree_distribution.png", fmts)
    return {}


# `--only` key -> the function that renders that figure from the processed tables.
PARQUET_FIGURES = {
    "affinity": affinity_distribution,
    "degree": degree_distribution,
    "protlen": protein_length,
    "smileslen": smiles_length,
}
SUPP4 = ("affinity", "degree", "protlen", "smileslen")


def load_processed(processed_dir: Path) -> dict:
    data = {}
    for ds in ("davis", "kiba"):
        data[ds] = {
            "pairs": pl.read_parquet(processed_dir / f"{ds}_pairs.parquet"),
            "drugs": pl.read_parquet(processed_dir / f"{ds}_drugs.parquet"),
            "targets": pl.read_parquet(processed_dir / f"{ds}_targets.parquet"),
        }
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True, type=Path)
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--leakage-parquet", type=Path, default=None)
    ap.add_argument("--only", choices=("all", "ecdf", "supp4") + SUPP4, default="all",
                    help="'ecdf': render the design 5.3 similarity figure alone; "
                         "'affinity'/'degree'/'protlen'/'smileslen': one figure alone; "
                         "'supp4': those four in one pass. Anything but 'all' leaves "
                         "results/eda_stats.json untouched")
    ap.add_argument("--formats", default="png",
                    help="comma-separated: png, pdf (pdf is the vector version)")
    args = ap.parse_args()
    figs = args.results_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fmts = tuple(f.strip() for f in args.formats.split(",") if f.strip())
    stats: dict = {}

    if args.only == "ecdf":
        # S-Fig 6 production path: the design 5.3 figure only, in the requested
        # formats. No other figure and no `eda_stats.json` is rewritten.
        return 0 if similarity_ecdf(args.leakage_parquet, figs, fmts) else 1

    if args.only != "all":
        # Single-figure / S-Fig 2-5 production path: the selected figures only, in
        # the requested formats, from the same functions `all` calls. The statistics
        # they compute are printed; `eda_stats.json` is not rewritten.
        selected = SUPP4 if args.only == "supp4" else (args.only,)
        data = load_processed(args.processed_dir)
        for key in selected:
            stats.update(PARQUET_FIGURES[key](data, figs, fmts))
        if stats:
            print(json.dumps(stats, indent=2))
        print("eda_stats.json not rewritten (--only", args.only, ")")
        return 0

    data = load_processed(args.processed_dir)

    # --- Fig 1: affinity distributions, censored mass highlighted
    stats.update(affinity_distribution(data, figs, fmts))

    # --- Fig 2: protein sequence lengths + truncation line
    stats.update(protein_length(data, figs, fmts))

    # --- Fig 3: canonical SMILES lengths + truncation line
    stats.update(smiles_length(data, figs, fmts))

    # --- Fig 4: pairs per drug / per target
    degree_distribution(data, figs, fmts)

    # --- Fig 5: train/test nearest-neighbour similarity ECDFs (design 5.3)
    similarity_ecdf(args.leakage_parquet, figs, fmts)

    (args.results_dir / "eda_stats.json").write_text(json.dumps(stats, indent=2),
                                                     encoding="utf-8")
    print("wrote", args.results_dir / "eda_stats.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
