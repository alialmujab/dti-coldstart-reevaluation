"""Stage 7 -- the three required figures, 300 dpi PNG + vector PDF, colour-blind-safe,
readable at single-column width. No titles inside the figures (captions go in the text).

  F1  results/figures/fig_cd_nemenyi.(png|pdf)   -- the design 7.2.2 critical-difference
                                                    diagram (supplement figure)
  F2  results/figures/fig_mse_by_regime.(png|pdf)-- per-regime pooled MSE with BCa CIs
  F3  results/figures/fig_a5_decomposition.(png|pdf) -- T_E = nu + delta with CIs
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
import common as C
S = C.S

CACHE = Path(__file__).resolve().parent / "cache"
FIG = C.FIGDIR
FIG.mkdir(parents=True, exist_ok=True)
QI = C.quarantine_index()
TAU7 = list(S.TAU_SETTINGS)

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


def save(fig, name):
    for ext in ("png", "pdf"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p)
        print("wrote", p)
    plt.close(fig)


# ============================================================== F2 MSE by regime
absol = json.loads((CACHE / "absolute_mse.json").read_text(encoding="utf-8"))
ix = {(r["dataset"], r["regime"], r["setting"]): r for r in absol}

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey="row")
for i, ds in enumerate(C.DATASETS):
    for j, rg in enumerate(C.REGIMES):
        ax = axes[i, j]
        ys, labels, cols, hatch = [], [], [], []
        for k, s in enumerate(TAU7):
            r = ix[(ds, rg, s)]
            q = (ds, rg, None, s) in QI
            ys.append((k, r["pooled_mse"], r["ci_low"], r["ci_high"], q))
            # no per-panel marker in the label: the y axis is shared across the row, so
            # a per-cell quarantine flag there would be wrong for the other panels. The
            # open marker carries it instead, panel by panel.
            labels.append(SHORT[s])
            cols.append(CB[s])
            hatch.append(q)
        for (kk, m, lo, hi, q), col in zip(ys, cols):
            k = kk
            ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.4,
                        color=col, ecolor=col, elinewidth=1.0, capsize=2.0,
                        alpha=0.45 if q else 1.0,
                        markerfacecolor="none" if q else col)
        fl = ix[(ds, rg, "Z1_constant")]["pooled_mse"]
        nf = ix[(ds, rg, "Z1_constant")]["noise_floor_mse_mean"]
        z2 = ix[(ds, rg, "Z2_nn_copy")]["pooled_mse"]
        ax.axvline(fl, color="#000000", lw=0.9, ls="--")
        ax.axvline(z2, color="#7D3C98", lw=0.9, ls=":")
        ax.axvline(nf, color="#999999", lw=0.9, ls="-.")
        ax.set_yticks(range(len(TAU7)))
        # NB: the axes share y, so set_yticklabels([]) on one would blank them all --
        # visibility is controlled with tick_params instead.
        ax.set_yticklabels(labels)
        ax.tick_params(labelleft=(j == 0))
        ax.invert_yaxis()
        ax.set_xlabel("test MSE (native affinity units²)" if i == 1 else "")
        ax.text(0.98, 0.04, f"{ds} / {rg}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7.5, style="italic")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
from matplotlib.lines import Line2D
axes[0, 0].legend(handles=[
    Line2D([], [], color="#000000", ls="--", lw=0.9,
           label="Z1 constant-predictor floor"),
    Line2D([], [], color="#7D3C98", ls=":", lw=0.9, label="Z2 NN-copy reference"),
    Line2D([], [], color="#999999", ls="-.", lw=0.9,
           label="irreducible noise floor"),
    Line2D([], [], color="#777777", marker="o", ls="none", ms=3.4,
           markerfacecolor="none",
           label="open marker = cell quarantined (design 8.4.1)")],
    loc="upper right", frameon=False, fontsize=5.8)
fig.supylabel("setting", fontsize=8)
fig.tight_layout()
save(fig, "fig_mse_by_regime")

# ============================================================ F1 CD diagram (7.2.2)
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
    # setting labels, best (rank 1) on the left
    nleft = int(np.ceil(k / 2))
    for pos, idx in enumerate(order):
        s = fn["settings"][idx]
        r = avg[idx]
        q = (fn["dataset"], fn["regime"], None, s) in QI
        lab = SHORT[s] + (" †" if q else "")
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
    # CD bar
    ax.hlines(1.12, lo, lo + cd, color="black", lw=1.6)
    ax.vlines([lo, lo + cd], 1.08, 1.16, color="black", lw=1.0)
    ax.text(lo + cd / 2, 1.18, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    # cliques: maximal groups whose rank span <= CD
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

# ======================================================= F3 A5 decomposition
a5p = json.loads((CACHE / "a5_pooled.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
panels = [("davis", "C1"), ("davis", "C2"), ("kiba", "C1"), ("kiba", "C2")]
for ax, (ds, ctrl) in zip(axes, panels):
    rs = [r for r in a5p if r["dataset"] == ds and r["control"] == ctrl]
    rs = sorted(rs, key=lambda r: ["M1_deepdta", "M2_graphdta", "M3_mlp",
                                   "C1b_rf_ecfp_aac"].index(r["setting"]))
    ypos = np.arange(len(rs))
    for y, r in zip(ypos, rs):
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
    ax.set_ylim(len(rs) - 0.5, -1.15)          # headroom for the panel label
    ax.set_xlabel("ΔMSE on E(k)")
    nu = rs[0]["n_units_pooled"]
    ax.text(0.02, 0.98, f"{ds} / {ctrl}\nn_units = {nu}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, style="italic")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7,
           bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
save(fig, "fig_a5_decomposition")
print("figures done")
