"""Stage 7b -- the GRAPHICAL ABSTRACT, a cropped and relabelled derivative of Figure 1.

It is NOT a new figure and NOT an upscaled PNG. It is the MSE half of
`s7_figures.py`'s FIG 1 (`fig_collapse`), re-rendered to vector from the same
artefacts, with:

  * the two concordance-index rows of Figure 1 cropped away (MSE only);
  * every label rewritten in words, because a graphical abstract carries no caption
    and may therefore use no symbol that only the paper defines ("M3_mlp", "Z1",
    "ΔMSE" etc. are all removed);
  * saturated colour on `M1_deepdta`, `M3_mlp` and `C1b_rf_ecfp_aac` only -- the two
    calibration-supported deep settings (design 11.5 S3/S5 demotes `M2_graphdta`)
    and the information-matched Random Forest -- and grey on every control, so that
    the random-split/cold-drug reversal carried by design 11.5 S5's four
    Holm-rejected tests is the one thing that reads at thumbnail size;
  * the individual fold values kept over the cell means (design 10 R5).

VALUE PROVENANCE -- the three permitted files only:
  * cell mean            `results/main_table.csv`  `mse_mean`
  * individual folds     `results/per_fold.csv`    `mse`
  * constant-predictor
    floor reference line  `results/main_table.csv` `const_floor_mse_mean`
No value is read from any report, any cache or any prose document, and nothing is
retyped: every number in the rendered output is fetched here at draw time.

THREE PROHIBITIONS, enforced by construction (they govern every figure annotation,
and a graphical abstract is one):

  1. design 10.3a item 4a -- `davis/coldtarget` `M3_mlp` vs `C2_ligand_only` may not
     be described in directional terms anywhere, including a figure annotation. This
     figure therefore carries NO comparative annotation of any kind: it has no text
     naming two settings, no arrow, no bracket, no "better/worse", no delta. Only
     positions on a measured axis.
  2. design 10.3 item 5.4 / structure item 34c -- the measured run-to-run movement is
     a demonstrated LOWER bound from four repeat runs and may never be drawn as a
     two-sided whisker. This figure draws NO error bar, NO whisker and NO "+-" of any
     kind, for any quantity.
  3. design 8.4.1 G5 -- a majority-quarantined cell publishes no mean at all, so
     nothing is drawn for it and the "no mean" annotation stays, or the Davis
     cold-drug column would read as missing data instead of as a withheld result.
     Minority-flagged cells ARE published, so they are drawn with an open marker and
     keep their flag count, exactly as in Figure 1.

Output (figures/): `graphical_abstract.pdf` (vector, primary) and
`graphical_abstract.tiff` (LZW, >= 1328 px on the horizontal, which is the longest
side) at 13 cm width. `fig_collapse.*` is not touched by this script.
"""
import io
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import common as C

pl = C.pl
FIG = C.FIGDIR
FIG.mkdir(parents=True, exist_ok=True)
QI = C.quarantine_index()

# Figure 1's style, unchanged where it applies; sizes reduced for the 13 cm canvas.
plt.rcParams.update({
    "font.size": 6, "axes.labelsize": 6.2, "axes.titlesize": 6.2,
    "xtick.labelsize": 5.4, "ytick.labelsize": 6.0, "legend.fontsize": 5.8,
    "figure.dpi": 300, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.0, "ytick.major.size": 0.0,
})

# Figure 1's Okabe-Ito colours for the three emphasised series; everything else grey.
EMPH = {"M1_deepdta": "#0072B2", "M3_mlp": "#D55E00", "C1b_rf_ecfp_aac": "#E69F00"}
GREY = "#9A9A9A"
# shape carries the learner family as well as colour, so the reversal survives both a
# thumbnail and a colour-blind reader: square = random forest, circle = neural model.
MARKER = {"C1a_rf_ecfp": "s", "C1b_rf_ecfp_aac": "s"}
# Relabelled in words: no setting code appears in the rendered output.
WORDS = {"M1_deepdta": "DeepDTA\n(deep network)",
         "M2_graphdta": "GraphDTA\n(deep network)",
         "M3_mlp": "neural network,\nfingerprint + protein",
         "C1a_rf_ecfp": "random forest,\nfingerprint only",
         "C1b_rf_ecfp_aac": "random forest,\nfingerprint + protein",
         "C2_ligand_only": "drug input only\n(control)",
         "C3_target_only": "protein input only\n(control)"}
REGIME_WORDS = {"random": "random\nsplit",
                "colddrug": "unseen\ndrugs",
                "coldtarget": "unseen\nproteins"}
DATASET_WORDS = {"davis": "Davis", "kiba": "KIBA"}

mt = C.main_table().filter(pl.col("arm").is_null())
pf = C.per_fold().filter(pl.col("arm").is_null())


def cell_mean(ds, rg, st):
    """The published cell mean, or None where design 8.4.1 G5 publishes no mean."""
    q = mt.filter((pl.col("dataset") == ds) & (pl.col("regime") == rg)
                  & (pl.col("setting") == st))
    if q.height == 0:
        return None
    if q.height != 1:
        raise RuntimeError(f"main_table.csv: {q.height} rows for {ds}/{rg}/{st}")
    return float(q["mse_mean"][0])


def fold_mse(ds, rg, st):
    q = (pf.filter((pl.col("dataset") == ds) & (pl.col("regime") == rg)
                   & (pl.col("setting") == st)).sort("fold"))
    return np.asarray(q["mse"].to_list(), dtype=np.float64)


def const_floor(ds, rg):
    """The cell's constant-predictor floor, asserted identical across its rows."""
    q = mt.filter((pl.col("dataset") == ds) & (pl.col("regime") == rg))
    v = np.unique(np.round(np.asarray(q["const_floor_mse_mean"].to_list(),
                                      dtype=np.float64), 9))
    if v.size != 1:
        raise RuntimeError(f"{ds}/{rg}: const_floor_mse_mean not unique: {v}")
    return float(v[0])


# ------------------------------------------------------------------ the canvas
# 13 cm wide; the horizontal is the longest side. Six panels in one row: the Davis
# group and the KIBA group side by side, three split regimes each.
WIDTH_CM = 13.0
FIGSIZE = (WIDTH_CM / 2.54, 7.0 / 2.54)
fig = plt.figure(figsize=FIGSIZE)
gs = fig.add_gridspec(
    1, 7, left=0.235, right=0.988, top=0.785, bottom=0.335,
    wspace=0.26, width_ratios=[1, 1, 1, 0.26, 1, 1, 1])
GSCOL = [0, 1, 2, 4, 5, 6]          # column 3 is the gap between the two datasets

axes = {}
panels = [(ds, rg) for ds in C.DATASETS for rg in C.REGIMES]

# per-dataset shared x-limits, computed from everything that will be drawn
xlim = {}
for ds in C.DATASETS:
    vals = []
    for rg in C.REGIMES:
        vals.append(const_floor(ds, rg))
        for st in C.TAU7:
            if C.is_majority(QI, ds, rg, st):
                continue
            m = cell_mean(ds, rg, st)
            if m is not None:
                vals.append(m)
            v = fold_mse(ds, rg, st)
            if v.size:
                vals += [float(v.min()), float(v.max())]
    lo, hi = min(vals), max(vals)
    pad = 0.06 * (hi - lo)
    xlim[ds] = (lo - pad, hi + pad)

for col, (ds, rg) in enumerate(panels):
    ax = fig.add_subplot(gs[0, GSCOL[col]])
    axes[(ds, rg)] = ax
    for k, st in enumerate(C.TAU7):
        emph = st in EMPH
        colour = EMPH.get(st, GREY)
        if C.is_majority(QI, ds, rg, st):
            # design 8.4.1 G5: no mean is published, so nothing is drawn. The
            # annotation stays, or the column reads as missing data.
            q = QI[(ds, rg, None, st)]
            ax.text(0.04, k, f"† no mean\n({q['n_failed_folds']} of "
                             f"{q['n_folds_present']} folds\nflagged)",
                    transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=4.0, color="#6E6E6E", style="italic", clip_on=False,
                    linespacing=1.0)
            continue
        mino = C.is_minority(QI, ds, rg, st)
        fv = fold_mse(ds, rg, st)
        # individual fold values, kept UNDER the cell mean and never averaged away
        ax.plot(fv, np.full(fv.size, k), marker="|", ls="none",
                ms=4.2 if emph else 3.2, color=colour,
                alpha=0.75 if emph else 0.45, mew=0.8 if emph else 0.6)
        m = cell_mean(ds, rg, st)
        # the cell mean. No error bar of any kind is drawn anywhere in this figure
        # (prohibition 2: the run-to-run movement is a one-sided lower bound).
        ax.plot([m], [k], marker=MARKER.get(st, "o"),
                ms=(3.1 if emph else 2.2) if st in MARKER else (3.3 if emph else 2.3),
                color=colour,
                markerfacecolor="none" if mino else colour,
                mew=0.8 if mino else 0.5, ls="none", clip_on=False, zorder=3)
        if mino:
            q = QI[(ds, rg, None, st)]
            ax.text(0.04, k + 0.37, f"‡ {q['n_failed_folds']} of "
                                    f"{q['n_folds_present']} folds\nflagged",
                    transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=4.0, color=colour, style="italic", clip_on=False,
                    linespacing=1.0)
    ax.axvline(const_floor(ds, rg), color="#000000", lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(*xlim[ds])
    ax.set_ylim(len(C.TAU7) - 0.5, -0.5)
    ax.set_yticks(range(len(C.TAU7)))
    first = (ds, rg) == (C.DATASETS[0], C.REGIMES[0])
    ax.set_yticklabels([WORDS[s] for s in C.TAU7] if first else [],
                       linespacing=0.95)
    if first:
        for t, s in zip(ax.get_yticklabels(), C.TAU7):
            t.set_color(EMPH.get(s, "#4D4D4D"))
    ax.grid(axis="x", alpha=0.22, lw=0.4)
    # faint row guides so a reader can carry the seven rows across to the KIBA group
    ax.set_yticks(np.arange(len(C.TAU7)) + 0.5, minor=True)
    ax.grid(axis="y", which="minor", alpha=0.18, lw=0.3)
    ax.tick_params(axis="x", pad=1.5)
    ax.set_title(REGIME_WORDS[rg], fontsize=6.0, pad=2.5)

# dataset names over each group of three panels (the two groups sit side by side)
for ds, cols in (("davis", (0, 2)), ("kiba", (3, 5))):
    a0 = axes[(ds, C.REGIMES[0])].get_position()
    a1 = axes[(ds, C.REGIMES[-1])].get_position()
    xmid = 0.5 * (a0.x0 + a1.x1)
    fig.text(xmid, 0.985, DATASET_WORDS[ds], ha="center", va="top", fontsize=8.0,
             fontweight="bold")
    fig.lines.append(plt.Line2D([a0.x0, a1.x1], [0.925, 0.925],
                                transform=fig.transFigure, color="#333333",
                                lw=0.7))

# axis label, in words, with no symbol the paper has to define
fig.text(0.605, 0.225, "test MSE (mean squared error on held-out pairs; "
                       "lower is better)", ha="center", va="center", fontsize=6.2)

fig.legend(handles=[
    Line2D([], [], color="#555555", marker="o", ls="none", ms=3.3,
           label="mean over 5 folds, neural model"),
    Line2D([], [], color="#555555", marker="s", ls="none", ms=3.1,
           label="mean over 5 folds, random forest"),
    Line2D([], [], color="#555555", marker="|", ls="none", ms=4.2, mew=0.8,
           label="individual fold values"),
    Line2D([], [], color="#000000", ls=(0, (3, 2)), lw=0.7,
           label="constant-predictor floor (predicting the training-set mean)"),
    Line2D([], [], color="#555555", marker="o", ls="none", ms=3.3,
           markerfacecolor="none", mew=0.8,
           label="‡ mean over all folds, flagged folds counted"),
    Line2D([], [], color="none", marker="", ls="none",
           label="† majority of folds flagged: no mean published")],
    loc="upper center", ncol=2, frameon=False, fontsize=5.4,
    bbox_to_anchor=(0.56, 0.185), handletextpad=0.6, columnspacing=1.0,
    labelspacing=0.45)

pdf = FIG / "graphical_abstract.pdf"
fig.savefig(pdf)

# TIFF for the submission system: rasterised ONCE from this same figure at 400 dpi
# (never resampled up from a PNG), flattened to RGB, LZW-compressed.
DPI = 400
tif = FIG / "graphical_abstract.tiff"
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
buf.seek(0)
im = Image.open(buf).convert("RGB")
im.save(tif, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))

proof = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if proof is not None:
    fig.savefig(proof, dpi=320)
plt.close(fig)

print("wrote", pdf, "(vector, "
      f"{WIDTH_CM:.1f} x {FIGSIZE[1] * 2.54:.1f} cm page)")
print("wrote", tif, f"({im.size[0]} x {im.size[1]} px at {DPI} dpi, "
                    f"{WIDTH_CM:.1f} x {FIGSIZE[1] * 2.54:.1f} cm, RGB, LZW)")
assert im.size[0] >= 1328 and im.size[0] > im.size[1], "spec: >=1328 px, longest side"
if proof is not None:
    print("wrote proof", proof)
print("emphasised (saturated):", ", ".join(EMPH))
print("majority-quarantined, nothing drawn:",
      "; ".join(f"{d}/{r}/{s}" for (d, r, a, s), v in QI.items()
                if a is None and v["quarantine_status"] == "quarantined_majority"
                and r in C.REGIMES))
print("minority-flagged, drawn open with flag count:",
      "; ".join(f"{d}/{r}/{s}" for (d, r, a, s), v in QI.items()
                if a is None and v["quarantine_status"] == "flagged_minority"
                and r in C.REGIMES))
