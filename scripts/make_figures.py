"""Generate the report figures from summary_metrics.json.

Layers, PCA and fusion use the combined two-shard data. Figures 5 and 6 show the
shard controls that motivated the revised conclusions.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
SRC = os.path.join(ROOT, "experiments", "summary_metrics.json")

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "figure.dpi": 200,
    "savefig.dpi": 300,
})

C = {"seen": "#4C72B0", "adm": "#C44E52", "glide": "#55A868", "grey": "#777777"}
SERIES = [("#4C72B0", "seen"), ("#C44E52", "ADM"), ("#55A868", "GLIDE")]


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, pad=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main() -> int:
    d = json.load(open(SRC))
    os.makedirs(OUT, exist_ok=True)

    # Fig 1: preprocessing grid
    g = d["preprocessing_grid_clip_global"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, key, title in [(axes[0], "adm", "Unseen ADM"),
                           (axes[1], "glide", "Unseen GLIDE")]:
        m = np.asarray(g[key])
        im = ax.imshow(m, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(g["kernels"])), g["kernels"])
        ax.set_yticks(range(len(g["sizes"])), [f"{s}px" for s in g["sizes"]])
        ax.set_xlabel("resampling kernel")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center",
                        color="white" if m[i, j] < 0.8 else "black", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.85, label="AUROC")
    fig.suptitle("CLIP global: canonicalisation changes the measured result", y=0.99,
                 fontsize=10)
    axes[1].tick_params(labelleft=False)
    fig.savefig(os.path.join(OUT, "fig1_preprocessing_grid.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 2: layer-wise transfer on combined data
    L = d["layers"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, label in [("seen", "seen BigGAN"), ("adm", "unseen ADM"),
                       ("glide", "unseen GLIDE")]:
        ax.plot(L["layer"], L[key], marker="o", ms=4, lw=1.6, color=C[key], label=label)
    style(ax, "Layer choice is not stable across shards", "CLIP ViT-B/32 layer", "AUROC")
    ax.set_xticks(L["layer"])
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(os.path.join(OUT, "fig2_layer_transfer.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: PCA sweep on combined data
    P = d["pca"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, label in [("seen", "seen BigGAN"), ("adm", "unseen ADM"),
                       ("glide", "unseen GLIDE")]:
        ax.plot(P["dims"], P[key], marker="o", ms=4, lw=1.6, color=C[key], label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(P["dims"], [str(x) for x in P["dims"]])
    style(ax, "PCA gains depend on the retained dimension", "retained principal components", "AUROC")
    ax.legend(frameon=False, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.42), ncol=3)
    fig.savefig(os.path.join(OUT, "fig3_pca_sweep.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 4: fusion on combined data
    F = d["fusion"]
    x = np.arange(len(F["systems"]))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for i, (key, label) in enumerate([("seen", "seen"), ("adm", "ADM"), ("glide", "GLIDE")]):
        ax.bar(x + (i - 1) * w, F[key], w, label=label, color=C[key])
    ax.set_xticks(x, F["systems"], fontsize=8)
    ax.set_ylim(0.6, 1.03)
    style(ax, "CLIP + DINOv2 fusion replicates on both unseen generators", "", "AUROC")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.30))
    fig.savefig(os.path.join(OUT, "fig4_fusion.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 5: replication across shards
    R = d["replication"]
    x = np.arange(2)
    nbar = len(R["data"])
    w = 0.8 / nbar
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    shades = ["#D3DFEE", "#93B1D6", "#5A84BC", "#1F4E8C"]
    for i, name in enumerate(R["data"]):
        vals = [R["adm"][i], R["glide"][i]]
        ax.bar(x + (i - (nbar - 1) / 2) * w, vals, w, label=name, color=shades[i % len(shades)])
    ax.set_xticks(x, ["ADM", "GLIDE"])
    ax.set_ylim(0.7, 1.0)
    style(ax, "Transfer does not replicate across data shards", "", "AUROC")
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, -0.28))
    fig.savefig(os.path.join(OUT, "fig5_replication.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 6: direction stability
    S = d["stability"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    bars = ax.bar(S["generators"], S["cos"], color=["#4C72B0", "#C44E52", "#55A868"])
    for b, v in zip(bars, S["cos"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                ha="center", fontsize=8)
    ax.set_ylim(0, 1.0)
    style(ax, "Mean-shift direction is unstable across shards",
          "", "cos(direction shard 0, shard 1)")
    fig.savefig(os.path.join(OUT, "fig6_direction_stability.png"), bbox_inches="tight")
    plt.close(fig)

    print("wrote figures to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
