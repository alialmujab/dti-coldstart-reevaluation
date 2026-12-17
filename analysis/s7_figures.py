"""Stage 7 -- the figures, 300 dpi PNG + vector PDF, colour-blind-safe, no titles inside
the figure (captions live in the text).

  FIG 1  results/figures/fig_collapse.(png|pdf)        -- the LOCKED "performance
         collapse" figure of design 12: MSE **and CI** per setting across the three
         regimes, both datasets, with the individual fold points overlaid on the mean,
         the BCa 95 % interval on the pooled MSE, and the constant-predictor floor as a
         reference line. (`fig_mse_by_regime` was the MSE-only draft; it is superseded
         and no longer written.)
  FIG 2  results/figures/fig_convergence.(png|pdf)     -- the LOCKED convergence figure:
         validation MSE vs epoch for M1/M2/M3 in every regime, one line per fold, with
         the selected checkpoint marked and the design 6.5 30-epoch floor drawn.
  FIG 3  results/figures/fig_a5_decomposition.(png|pdf)-- T_E = nu + delta with BCa CIs.
  FIG S1 results/figures/fig_cd_nemenyi.(png|pdf)      -- the design 7.2.2
         critical-difference diagram (supplement).

design 8.4.1 G5 consistency (audit 5 item 1.5 and brief item f): a MAJORITY-flagged cell
publishes no mean at all, so no mean of one is drawn in any figure -- its row is drawn
empty and labelled. A MINORITY-flagged cell IS published as its all-folds mean, so it is
drawn, with a hatched marker and its flag count in the tick label. The figure and the
table therefore now say the same thing, which they did not before.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
FIG = C.FIGDIR
FIG.mkdir(parents=True, exist_ok=True)
QI = C.quarantine_index()
TAU7 = list(S.TAU_SETTINGS)
pf = C.per_fold()

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
})

# Okabe-Ito, colour-blind safe
CB = {"M1_deepdta": "#0072B2", "M2_graphdta": "#009E73", "M3_mlp": "#D55E00",
      "C1a_rf_ecfp": "#CC79A7", "C1b_rf_ecfp_aac": "#E69F00",
      "C2_ligand_only": "#56B4E9", "C3_target_only": "#8C8C8C",
      "Z1_constant": "#000000", "Z2_nn_copy": "#7D3C98"}
SHORT = {"M1_deepdta": "M1 DeepDTA", "M2_graphdta": "M2 GraphDTA", "M3_mlp": "M3 MLP",
         "C1a_rf_ecfp": "C1a RF(ECFP)", "C1b_rf_ecfp_aac": "C1b RF(ECFP+AAC)",
         "C2_ligand_only": "C2 ligand-only", "C3_target_only": "C3 target-only",
         "Z1_constant": "Z1 constant", "Z2_nn_copy": "Z2 NN-copy"}


def maj(ds, rg, st):
    return C.is_majority(QI, ds, rg, st)


def mino(ds, rg, st):
    return C.is_minority(QI, ds, rg, st)


def fold_values(ds, rg, st, col):
    q = (pf.filter((C.pl.col("dataset") == ds) & (C.pl.col("regime") == rg)
                   & (C.pl.col("setting") == st) & C.pl.col("arm").is_null())
         .sort("fold"))
    return np.asarray(q[col].to_list(), dtype=np.float64)


def save(fig, name):
    for ext in ("png", "pdf"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p)
        print("wrote", p)
    plt.close(fig)


absol = json.loads((CACHE / "absolute_mse.json").read_text(encoding="utf-8"))
ix = {(r["dataset"], r["regime"], r["setting"]): r for r in absol}

# ====================================================== FIG 1 performance collapse
# rows: (dataset, metric); columns: regime. MSE panels carry the pooled BCa interval,
# the five fold points and the constant-predictor floor; CI panels carry the fold mean,
# the five fold points and the 0.5 chance line.
rows = [(ds, m) for ds in C.DATASETS for m in ("mse", "ci")]
fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 9.4))
for i, (ds, metric) in enumerate(rows):
    for j, rg in enumerate(C.REGIMES):
        ax = axes[i, j]
        labels = []
        for k, s in enumerate(TAU7):
            r = ix[(ds, rg, s)]
            m_ = maj(ds, rg, s)
            n_ = mino(ds, rg, s)
            q = QI.get((ds, rg, None, s))
            lab = SHORT[s]
            if m_:
                lab += " †"
            elif n_:
                lab += f" ‡{q['n_failed_folds']}/{q['n_folds_present']}"
            labels.append(lab)
            if m_:
                # design 8.4.1 G5: no mean at all -- nothing is drawn for this cell.
                # The y-tick labels are shown only in the first column, so the flag is
                # annotated inside the panel it applies to, or it would be invisible.
                ax.text(0.03, k - 0.28,
                        f"† no mean ({q['n_failed_folds']}/{q['n_folds_present']} "
                        "flagged)", transform=ax.get_yaxis_transform(),
                        va="center", ha="left", fontsize=5.6, color="#8C8C8C",
                        style="italic", clip_on=True)
                continue
            fv = fold_values(ds, rg, s, metric)
            ax.plot(fv, np.full(fv.size, k), marker="|", ls="none", ms=4.5,
                    color=CB[s], alpha=0.55, mew=0.9)
            if metric == "mse":
                point, lo, hi = r["pooled_mse"], r["ci_low"], r["ci_high"]
                ax.errorbar(point, k, xerr=[[point - lo], [hi - point]], fmt="o",
                            ms=3.4, color=CB[s], ecolor=CB[s], elinewidth=1.0,
                            capsize=2.0,
                            markerfacecolor="none" if n_ else CB[s])
            else:
                ax.plot(float(np.mean(fv)), k, marker="o", ms=3.4, color=CB[s],
                        markerfacecolor="none" if n_ else CB[s], ls="none")
            if n_:
                ax.text(0.03, k - 0.28,
                        f"‡ {q['n_failed_folds']}/{q['n_folds_present']} folds flagged "
                        f"({q['flagged_folds']})",
                        transform=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=5.6, color=CB[s], style="italic", clip_on=True)
        if metric == "mse":
            ax.axvline(ix[(ds, rg, "Z1_constant")]["pooled_mse"], color="#000000",
                       lw=0.9, ls="--")
            ax.axvline(ix[(ds, rg, "Z1_constant")]["noise_floor_mse_mean"],
                       color="#999999", lw=0.9, ls="-.")
            ax.axvline(ix[(ds, rg, "Z2_nn_copy")]["pooled_mse"], color="#7D3C98",
                       lw=0.9, ls=":")
            ax.set_xlabel("test MSE (affinity units²)")
        else:
            ax.axvline(0.5, color="#000000", lw=0.9, ls="--")
            ax.axvline(float(np.mean(fold_values(ds, rg, "Z2_nn_copy", "ci"))),
                       color="#7D3C98", lw=0.9, ls=":")
            ax.set_xlim(0.45, 1.0)
            ax.set_xlabel("concordance index")
        ax.set_yticks(range(len(TAU7)))
        ax.set_yticklabels(labels if j == 0 else [])
        ax.invert_yaxis()
        ax.text(0.98, 0.03, f"{ds} / {rg}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, style="italic")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
# the legend goes BELOW the panels: in the superseded draft it was placed inside the
# top-left axes and overlapped its y-tick labels (audit 5 minor 3)
fig.legend(handles=[
    Line2D([], [], color="#777777", marker="o", ls="none", ms=3.4,
           label="pooled estimate (MSE: with BCa 95 % CI)"),
    Line2D([], [], color="#777777", marker="|", ls="none", ms=4.5,
           label="individual fold values (5 folds)"),
    Line2D([], [], color="#000000", ls="--", lw=0.9,
           label="Z1 constant-predictor floor / CI = 0.5 chance level"),
    Line2D([], [], color="#7D3C98", ls=":", lw=0.9, label="Z2 NN-copy reference"),
    Line2D([], [], color="#999999", ls="-.", lw=0.9, label="irreducible noise floor"),
    Line2D([], [], color="#777777", marker="o", ls="none", ms=3.4,
           markerfacecolor="none",
           label="‡ k/n folds flagged: published all-folds mean (design 8.4.1 G5)"),
    Line2D([], [], color="none", marker="", ls="none",
           label="† majority flagged: no mean is published, nothing is drawn")],
    loc="lower center", ncol=2, frameon=False, fontsize=6.6,
    bbox_to_anchor=(0.5, -0.035))
fig.supylabel("setting", fontsize=8)
fig.tight_layout(rect=(0, 0.035, 1, 1))
save(fig, "fig_collapse")

# ================================================== FIG 2 convergence curves (locked)
conv = json.loads((CACHE / "convergence.json").read_text(encoding="utf-8"))
curves = {(r["dataset"], r["regime"], r["setting"], r["fold"]): r
          for r in conv["per_run"] if r["arm"] is None and r["regime"] in C.REGIMES}
MODELS = ["M1_deepdta", "M2_graphdta", "M3_mlp"]
MISSING_CURVES = []
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True)
for i, ds in enumerate(C.DATASETS):
    for j, rg in enumerate(C.REGIMES):
        ax = axes[i, j]
        for st in MODELS:
            for fold in range(5):
                r = curves.get((ds, rg, st, fold))
                if r is None:
                    # audit 6 robustness note: this used to `continue` silently, so a
                    # missing curve would have shrunk the figure with no trace. The
                    # grid is complete today (3 models x 5 folds x 6 cells = 90), and
                    # if it ever is not, the run is named rather than dropped.
                    MISSING_CURVES.append(f"{ds}/{rg}/{st}/fold {fold}")
                    continue
                tl = C.pl.read_csv(r["train_log"])
                ax.plot(tl["epoch"].to_list(), tl["val_mse"].to_list(),
                        color=CB[st], lw=0.7, alpha=0.5)
                be = int(r["best_epoch"])
                ax.plot([be], [float(tl["val_mse"][be - 1])], marker="o", ms=2.6,
                        color=CB[st], markerfacecolor="white", mew=0.7)
        ax.axvline(30, color="#555555", lw=0.8, ls="--")
        # the validation-set constant-predictor level of this cell, read from the runs'
        # own `val_const_floor_mse` (identical across settings of a cell by definition)
        fl = float(np.nanmean(fold_values(ds, rg, "M1_deepdta", "val_const_floor_mse")))
        if np.isfinite(fl):
            ax.axhline(fl, color="#000000", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.text(0.98, 0.95, f"{ds} / {rg}", transform=ax.transAxes, ha="right",
                va="top", fontsize=7, style="italic")
        if i == 1:
            ax.set_xlabel("epoch")
        ax.grid(alpha=0.22, lw=0.5)
fig.supylabel("validation MSE (affinity units², log scale)", fontsize=8)
fig.legend(handles=[Line2D([], [], color=CB[s], lw=1.2, label=SHORT[s])
                    for s in MODELS] + [
    Line2D([], [], color="#777777", marker="o", ls="none", ms=2.6,
           markerfacecolor="white", label="selected checkpoint (best epoch)"),
    Line2D([], [], color="#555555", ls="--", lw=0.8,
           label="design 6.5 epoch floor (30)"),
    Line2D([], [], color="#000000", ls=":", lw=0.8,
           label="constant-predictor level on validation")],
    loc="lower center", ncol=3, frameon=False, fontsize=6.8,
    bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig_convergence")
if MISSING_CURVES:
    print(f"!! {len(MISSING_CURVES)} convergence curves MISSING and not drawn: "
          + "; ".join(MISSING_CURVES))
else:
    print(f"convergence figure: all {len(MODELS) * 5 * len(C.DATASETS) * len(C.REGIMES)}"
          " curves present")

# ============================================================ FIG S1 CD diagram (7.2.2)
rank = json.loads((CACHE / "rank.json").read_text(encoding="utf-8"))
pinned = [f for f in rank["friedman_nemenyi"] if f["variant"] == "pinned_7_settings"]
fig, axes = plt.subplots(len(pinned), 1, figsize=(7.2, 1.55 * len(pinned)))
for ax, fn in zip(np.atleast_1d(axes), pinned):
    avg = np.asarray(fn["average_ranks"])
    order = np.argsort(avg)
    k, cd = fn["k"], fn["critical_difference"]
    lo, hi = 1, k
    ax.set_xlim(lo - 0.25, hi + 0.25)
    ax.set_ylim(-1.0, 1.25)
    ax.axis("off")
    ax.hlines(0.75, lo, hi, color="black", lw=0.9)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.70, 0.80, color="black", lw=0.9)
        ax.text(t, 0.88, str(t), ha="center", va="bottom", fontsize=6.5)
    nleft = int(np.ceil(k / 2))
    for pos, idx in enumerate(order):
        s = fn["settings"][idx]
        r = avg[idx]
        lab = SHORT[s]
        if maj(fn["dataset"], fn["regime"], s):
            lab += " †"
        elif mino(fn["dataset"], fn["regime"], s):
            lab += " ‡"
        if pos < nleft:
            y = 0.45 - 0.17 * pos
            ax.plot([r, r, lo - 0.2], [0.72, y, y], color=CB[s], lw=0.8)
            ax.text(lo - 0.25, y, f"{lab} ({r:.2f})", ha="right", va="center",
                    fontsize=6.5, color=CB[s])
        else:
            y = 0.45 - 0.17 * (k - 1 - pos)
            ax.plot([r, r, hi + 0.2], [0.72, y, y], color=CB[s], lw=0.8)
            ax.text(hi + 0.25, y, f"({r:.2f}) {lab}", ha="left", va="center",
                    fontsize=6.5, color=CB[s])
    ax.hlines(1.12, lo, lo + cd, color="black", lw=1.6)
    ax.vlines([lo, lo + cd], 1.08, 1.16, color="black", lw=1.0)
    ax.text(lo + cd / 2, 1.18, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    srt = order[np.argsort(avg[order])]
    ylvl = -0.12
    drawn = []
    for a in range(k):
        b = a
        while b + 1 < k and avg[srt[b + 1]] - avg[srt[a]] <= cd:
            b += 1
        if b > a and not any(a >= x and b <= y for x, y in drawn):
            drawn.append((a, b))
            ax.hlines(ylvl, avg[srt[a]], avg[srt[b]], color="black", lw=2.2)
            ylvl -= 0.16
    ax.text(hi + 0.25, -0.75, f"{fn['dataset']} / {fn['regime']}  "
            f"(Friedman p = {fn['friedman_p']:.1e}, N = {fn['n_blocks']} folds, "
            f"k = {fn['k']})",
            ha="right", va="center", fontsize=7, style="italic")
fig.tight_layout()
save(fig, "fig_cd_nemenyi")

# ======================================================= FIG 3 A5 decomposition
a5p = json.loads((CACHE / "a5_pooled.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
panels = [("davis", "C1"), ("davis", "C2"), ("kiba", "C1"), ("kiba", "C2")]
ORDER = ["M1_deepdta", "M2_graphdta", "M3_mlp", "C1b_rf_ecfp_aac"]
for ax, (ds, ctrl) in zip(axes, panels):
    rs = sorted([r for r in a5p if r["dataset"] == ds and r["control"] == ctrl],
                key=lambda r: ORDER.index(r["setting"]))
    ypos = np.arange(len(rs))
    for y, r in zip(ypos, rs):
        if not r.get("computable", True):
            ax.text(0.02, y, "not computable", fontsize=6.2, va="center",
                    style="italic", color="#B00020",
                    transform=ax.get_yaxis_transform())
            continue
        if r.get("components_withheld"):
            # design 8.4.2 L6: the components themselves are withheld, so nothing may
            # be drawn for this row -- the figure must not reinstate what the table
            # withholds (the audit-5 § 1.5 defect, in the other direction)
            ax.text(0.02, y, "components withheld\n(design 8.4.2 condition "
                             f"{r.get('components_withheld_codes', '2')})",
                    fontsize=5.8, va="center", style="italic", color="#B00020",
                    transform=ax.get_yaxis_transform())
            continue
        ax.barh(y - 0.17, r["nu"]["estimate"], height=0.3, color="#0072B2",
                label="ν (entity novelty)" if y == 0 else None)
        ax.barh(y + 0.17, r["delta"]["estimate"], height=0.3, color="#E69F00",
                label="δ (size + diversity)" if y == 0 else None)
        ax.errorbar(r["nu"]["estimate"], y - 0.17,
                    xerr=[[r["nu"]["estimate"] - r["nu"]["ci_low"]],
                          [r["nu"]["ci_high"] - r["nu"]["estimate"]]],
                    fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0)
        ax.errorbar(r["delta"]["estimate"], y + 0.17,
                    xerr=[[r["delta"]["estimate"] - r["delta"]["ci_low"]],
                          [r["delta"]["ci_high"] - r["delta"]["estimate"]]],
                    fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0)
        ax.plot(r["T_E"]["estimate"], y, marker="D", ms=3.2, color="black",
                label="T_E = ν + δ" if y == 0 else None)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(ypos)
    ax.set_yticklabels([SHORT[r["setting"]] for r in rs])
    ax.set_ylim(len(rs) - 0.5, -1.15)
    ax.set_xlabel("ΔMSE on E(k)")
    nu = next((r["n_units_pooled"] for r in rs
               if r.get("computable", True) and not r.get("components_withheld")), None)
    ax.text(0.02, 0.98, f"{ds} / {ctrl}\nn_units = {nu}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, style="italic")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7,
           bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
save(fig, "fig_a5_decomposition")

# the MSE-only draft is superseded by fig_collapse: remove it so no stale figure that
# contradicts the main table survives in results/figures/
for ext in ("png", "pdf"):
    old = FIG / f"fig_mse_by_regime.{ext}"
    if old.is_file():
        old.unlink()
        print("removed superseded", old)
print("figures done")
