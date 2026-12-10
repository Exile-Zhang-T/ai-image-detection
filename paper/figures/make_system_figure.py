"""Draw the routed-detector architecture for the system paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
INK = "#10233A"
MUTED = "#5B6B7C"
BLUE = "#2E6FA7"
GREEN = "#2E7D5B"
RED = "#C0392B"
LIGHT = "#F2F5F8"
RULE = "#D7DEE6"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.linewidth": 0.0,
    }
)


def box(ax, x, y, w, h, title, lines, color=INK, fill=LIGHT, dashed=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.2 if not dashed else 1.1,
        edgecolor=color,
        facecolor=fill,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.16,
        title,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color=color,
        zorder=3,
    )
    for index, line in enumerate(lines):
        ax.text(
            x + w / 2,
            y + h - 0.36 - index * 0.16,
            line,
            ha="center",
            va="top",
            fontsize=8,
            color=MUTED,
            zorder=3,
        )


def arrow(ax, start, end, color=MUTED, dashed=False, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.1,
            color=color,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Input and shared features
    box(ax, 0.25, 3.35, 2.1, 1.55, "Input", ["JPEG / PNG", "size / pixel checks"])
    box(
        ax,
        2.75,
        3.35,
        2.7,
        1.55,
        "Frozen features",
        ["CLIP L10 CLS (768-d)", "DINOv2 mean token (384-d)"],
        BLUE,
    )
    arrow(ax, (2.35, 4.12), (2.75, 4.12))

    # Low-resolution branch
    box(
        ax,
        2.75,
        1.35,
        2.7,
        1.25,
        "32×32 specialist",
        ["CIFAKE train split", "max side ≤ 32"],
        GREEN,
    )
    arrow(ax, (1.3, 3.35), (1.3, 2.0), color=GREEN)
    arrow(ax, (1.3, 2.0), (2.75, 2.0), color=GREEN)

    # Router
    box(
        ax,
        6.0,
        3.35,
        2.2,
        1.55,
        "Domain router",
        ["CLIP L10 logit", "legacy vs modern", "±1 band → abstain"],
        RED,
    )
    arrow(ax, (5.45, 4.12), (6.0, 4.12), color=RED)

    # Branches
    box(
        ax,
        8.75,
        4.35,
        2.15,
        1.2,
        "Legacy branch",
        ["CLIP + DINO fusion", "temperature"],
        BLUE,
    )
    box(
        ax,
        8.75,
        2.95,
        2.15,
        1.2,
        "Modern branch",
        ["OpenFakeTiny CLIP", "Platt / target profile"],
        GREEN,
    )
    arrow(ax, (8.2, 4.25), (8.75, 4.85), color=BLUE, rad=-0.1)
    arrow(ax, (8.2, 3.95), (8.75, 3.55), color=GREEN, rad=0.1)

    # Decision
    box(
        ax,
        11.35,
        3.35,
        1.9,
        2.2,
        "Decision",
        ["temperature / Platt", "model_score", "calibrated p", "ai / real / abstain"],
        INK,
        fill="#FFFFFF",
    )
    arrow(ax, (10.9, 4.9), (11.35, 4.7), color=BLUE)
    arrow(ax, (10.9, 3.55), (11.35, 3.8), color=GREEN)
    arrow(ax, (5.45, 1.975), (11.35, 2.3), color=GREEN, rad=-0.12)

    # Registered target profile
    box(
        ax,
        6.0,
        0.55,
        4.7,
        1.1,
        "Registered target profile (optional)",
        ["labelled target sample → branch + Platt + target FPR", "selector: apply / abstain / fallback"],
        RED,
        fill="#FFFFFF",
        dashed=True,
    )
    arrow(ax, (8.35, 1.65), (8.35, 2.95), color=RED, dashed=True)
    ax.text(8.55, 2.25, "declared or selected", fontsize=7.5, color=RED, rotation=90)

    # Legend
    ax.text(0.25, 0.35, "solid: automatic path", fontsize=8, color=MUTED)
    ax.text(0.25, 0.12, "dashed: optional registered-domain path", fontsize=8, color=MUTED)

    fig.savefig(HERE / "fig_system_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "fig_system_architecture.pdf", bbox_inches="tight", facecolor="white")
    print("wrote", HERE / "fig_system_architecture.png")


if __name__ == "__main__":
    main()
