"""Generate the four report figures from summary_metrics.json."""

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
    for ax, key, title in [
        (axes[0], "adm", "Unseen ADM"),
        (axes[1], "glide", "Unseen GLIDE"),
    ]:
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
    fig.suptitle("CLIP global: canonicalisation changes the measured result", y=0.99, fontsize=10)
    axes[1].tick_params(labelleft=False)
    fig.savefig(os.path.join(OUT, "fig1_preprocessing_grid.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 2: layer-wise transfer
    L = d["layers"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, label in [("seen", "seen BigGAN"), ("adm", "unseen ADM"), ("glide", "unseen GLIDE")]:
        ax.plot(L["layer"], L[key], marker="o", ms=4, lw=1.6, color=C[key], label=label)
    ax.axvspan(9.6, 11.4, color="#DDDDDD", alpha=0.5, zorder=0)
    style(ax, "Layer depth: 10-11 transfer best", "CLIP ViT-B/32 layer", "AUROC")
    ax.set_xticks(L["layer"])
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig2_layer_transfer.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: PCA sweep
    P = d["pca"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, label in [("seen", "seen BigGAN"), ("adm", "unseen ADM"), ("glide", "unseen GLIDE")]:
        ax.plot(P["dims"], P[key], marker="o", ms=4, lw=1.6, color=C[key], label=label)
    ax.axvline(64, color=C["grey"], ls="--", lw=1, alpha=0.7)
    ax.text(66, 1.015, "64 dims", color=C["grey"], fontsize=8)
    ax.set_ylim(0.72, 1.03)
    ax.set_xscale("log", base=2)
    ax.set_xticks(P["dims"], [str(x) for x in P["dims"]])
    style(ax, "Fewer dimensions, better transfer", "retained principal components", "AUROC")
    ax.legend(frameon=False, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.42), ncol=3)
    fig.savefig(os.path.join(OUT, "fig3_pca_sweep.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 4: fusion
    F = d["fusion"]
    x = np.arange(len(F["systems"]))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, (key, label) in enumerate([("seen", "seen"), ("adm", "ADM"), ("glide", "GLIDE")]):
        ax.bar(x + (i - 1) * w, F[key], w, label=label, color=C[key])
    ax.set_xticks(x, F["systems"], fontsize=8)
    ax.set_ylim(0.75, 1.03)
    style(ax, "Fusion helps the hardest generator", "", "AUROC")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.30))
    fig.savefig(os.path.join(OUT, "fig4_fusion.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 5: shift decomposition
    D = d["decomposition"]
    x = np.arange(len(D["targets"]))
    w = 0.3
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.bar(x - w / 2, D["shared"], w, label="BigGAN-shared component", color=C["seen"])
    ax.bar(x + w / 2, D["residual"], w, label="orthogonal residual", color=C["adm"])
    for i, o in zip(x, D["oracle"]):
        ax.hlines(o, i - 0.5, i + 0.5, color=C["grey"], ls="--", lw=1,
                  label="oracle direction" if i == 0 else None)
    ax.set_xticks(x, [f"{t}\n(orthogonal {f*100:.0f}%)"
                      for t, f in zip(D["targets"], D["orth_frac"])], fontsize=8)
    ax.set_ylim(0.5, 1.02)
    style(ax, "Transfer fails because the evidence is orthogonal", "", "AUROC")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.48), ncol=1)
    fig.savefig(os.path.join(OUT, "fig5_shift_decomposition.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 6: orthogonal fraction vs transfer, five generators
    T = d["transfer_curve"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.scatter(T["orth"], T["shared"], color=C["seen"], s=28,
               label="BigGAN-shared direction")
    ax.scatter(T["orth"], T["probe"], color=C["adm"], s=28, marker="s",
               label="trained probe")
    for name, x, y in zip(T["targets"], T["orth"], T["shared"]):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("orthogonal fraction of target shift")
    ax.set_ylabel("AUROC on unseen generator")
    ax.set_title("Accessibility drops as evidence turns orthogonal", fontsize=10)
    ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(os.path.join(OUT, "fig6_transfer_curve.png"), bbox_inches="tight")
    plt.close(fig)

    print("wrote figures to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
