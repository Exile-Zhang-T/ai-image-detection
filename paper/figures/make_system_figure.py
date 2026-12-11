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
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.3 if not dashed else 1.2,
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
            y + h - 0.42 - index * 0.21,
            line,
            ha="center",
            va="top",
            fontsize=8.2,
            color=MUTED,
            zorder=3,
        )


def arrow(ax, start, end, color=MUTED, dashed=False, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.25,
            color=color,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def elbow_arrow(ax, points, color=MUTED, dashed=False):
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=1.25,
        linestyle="--" if dashed else "-",
        solid_capstyle="round",
        zorder=1,
    )
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed, rad=0.0)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # Input and shared frozen features
    box(ax, 0.20, 3.65, 2.00, 1.45, "Input", ["JPEG / PNG", "size / pixel checks"])
    box(
        ax,
        2.65,
        3.65,
        2.65,
        1.45,
        "Frozen features",
        ["CLIP L10 CLS (768-d)", "DINOv2 mean token (384-d)"],
        BLUE,
    )
    arrow(ax, (2.22, 4.38), (2.63, 4.38), color=INK)

    # Domain router
    box(
        ax,
        5.90,
        3.65,
        2.25,
        1.45,
        "Domain router",
        ["CLIP L10 logit", "legacy vs modern", "|logit| ≤ 1 → abstain"],
        RED,
    )
    arrow(ax, (5.32, 4.38), (5.88, 4.38), color=RED)
    ax.text(5.60, 4.54, "> 32 px", ha="center", va="bottom", fontsize=7.5, color=MUTED)

    # Legacy & Modern branches
    box(
        ax,
        8.75,
        4.45,
        2.10,
        1.15,
        "Legacy branch",
        ["CLIP + DINO fusion", "temperature scaling"],
        BLUE,
    )
    box(
        ax,
        8.75,
        3.05,
        2.10,
        1.15,
        "Modern branch",
        ["OpenFakeTiny CLIP", "temperature scaling"],
        GREEN,
    )
    arrow(ax, (8.17, 4.60), (8.73, 5.02), color=BLUE, rad=-0.08)
    arrow(ax, (8.17, 4.15), (8.73, 3.62), color=GREEN, rad=0.08)

    # Decision box (tall enough to receive all branches cleanly)
    box(
        ax,
        11.40,
        2.65,
        1.90,
        2.95,
        "Decision",
        ["model_score", "calibrated p", "threshold & route", "ai / real / abstain"],
        INK,
        fill="#FFFFFF",
    )
    arrow(ax, (10.87, 5.02), (11.38, 5.02), color=BLUE)
    arrow(ax, (10.87, 3.62), (11.38, 3.90), color=GREEN)

    # Registered target profile (optional) -- placed cleanly below Router & Modern branch
    box(
        ax,
        5.90,
        1.55,
        4.95,
        1.10,
        "Registered target profile (optional)",
        [
            "labelled target sample → selects best branch + Platt + target FPR",
            "selector: apply / abstain / fallback",
        ],
        RED,
        fill="#FFFFFF",
        dashed=True,
    )
    arrow(ax, (7.02, 3.63), (7.02, 2.67), color=RED, dashed=True)
    ax.text(
        7.14,
        3.15,
        "declared or\nauto-selected",
        ha="left",
        va="center",
        fontsize=7.5,
        color=RED,
    )
    elbow_arrow(
        ax,
        [(10.87, 2.10), (11.15, 2.10), (11.15, 3.15), (11.38, 3.15)],
        color=RED,
        dashed=True,
    )

    # Low-resolution specialist -- placed at bottom-left, elbow routes cleanly underneath to Decision
    box(
        ax,
        2.65,
        0.45,
        2.65,
        1.20,
        "32×32 specialist",
        ["CIFAKE train split", "CLIP + DINO (max side ≤ 32)"],
        GREEN,
    )
    arrow(ax, (3.98, 3.63), (3.98, 1.67), color=GREEN)
    ax.text(
        4.10,
        2.65,
        "max side ≤ 32",
        ha="left",
        va="center",
        fontsize=7.5,
        color=GREEN,
    )
    elbow_arrow(
        ax,
        [(5.32, 1.05), (12.35, 1.05), (12.35, 2.63)],
        color=GREEN,
        dashed=False,
    )

    # Legend (cleanly below all boxes)
    ax.text(0.20, 0.06, "solid: automatic path", fontsize=8.2, color=MUTED)
    ax.text(2.55, 0.06, "dashed: optional registered-domain path", fontsize=8.2, color=RED)

    fig.savefig(HERE / "fig_system_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "fig_system_architecture.pdf", bbox_inches="tight", facecolor="white")
    print("wrote", HERE / "fig_system_architecture.png")


if __name__ == "__main__":
    main()
