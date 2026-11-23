"""Render the five-seed S5 vs S6 WildFake comparison.

S5 = CLIP L10 + native DINO mean
S6 = CLIP L10 + canonical DINO mean

Source: results/ablation_s5_s6_final.json.
Output: paper/figures/fig_s5_s6_final.pdf and .png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "ablation_s5_s6_final.json"
OUT_PDF = ROOT / "paper" / "figures" / "fig_s5_s6_final.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig_s5_s6_final.png"


def main() -> None:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    summary = payload["summary"]

    labels = ["S5\nnative DINO mean", "S6\ncanonical DINO mean"]
    systems = ["s5", "s6"]
    means = np.array([summary[s]["test_auroc"]["mean"] for s in systems])
    stds = np.array([summary[s]["test_auroc"]["std"] for s in systems])
    values = [summary[s]["test_auroc"]["values"] for s in systems]

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(4.6, 3.25), constrained_layout=True)
    x = np.arange(len(systems))
    colors = ["#4477AA", "#EE6677"]
    ax.bar(
        x,
        means,
        width=0.55,
        yerr=stds,
        capsize=3,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        error_kw={"elinewidth": 0.9, "capthick": 0.9},
        zorder=2,
    )

    # Paired seed points; jitter is only for visibility.
    rng = np.random.RandomState(0)
    for i, vals in enumerate(values):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(
            np.full(len(vals), x[i]) + jitter,
            vals,
            s=14,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )

    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(
            x[i],
            mean + std + 0.0011,
            f"{mean:.4f}\n±{std:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    delta = payload["delta_s6_minus_s5"]["test_auroc"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Test AUROC (mean ± std, 5 seeds)")
    ax.set_ylim(0.955, 0.990)
    ax.set_yticks(np.arange(0.955, 0.991, 0.005))
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "WildFake 30k, group × condition 70/15/15\n"
        f"S6 − S5 = {delta['mean']:+.4f} ± {delta['std']:.4f}",
        fontsize=8.5,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
