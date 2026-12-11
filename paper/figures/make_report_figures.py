"""Generate Figure 2 (external failure) and Figure 3 (target adaptation)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK = "#10233A"
MUTED = "#5B6B7C"
BLUE = "#2E6FA7"
GREEN = "#2E7D5B"
RED = "#C0392B"
LIGHT = "#F2F5F8"
RULE = "#D7DEE6"

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": RULE})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)


def figure_external() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    domains = ["WildFake\n(in-domain)", "CIFAKE\n(32×32)", "Synthbuster+\n(13 gens)", "OpenFake\n(2025–26)"]
    auroc = [0.9761, 0.5794, 0.6820, 0.8467]
    tpr = [0.6837, 0.0265, 0.1135, 0.3908]
    colors = [GREEN, RED, RED, BLUE]

    for ax, values, ylabel, title, ymax in (
        (axes[0], auroc, "AUROC", "Ranking quality", 1.02),
        (axes[1], tpr, "TPR at 1% FPR", "Low-FPR operating point", 0.75),
    ):
        bars = ax.bar(domains, values, color=colors, width=0.62, zorder=2)
        ax.axhline(0.5 if ylabel == "AUROC" else 0.0, color=MUTED, linewidth=0.8, linestyle="--")
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel, color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
        for bar, value in zip(bars, values):
            label_str = f"{value + 1e-9:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + ymax * 0.025,
                label_str,
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )
        style(ax)

    labels = ["FLUX.1-dev", "Imagen 3", "SD3", "SDXL", "GLIDE", "DALL·E 3"]
    wins = [0.500, 0.545, 0.585, 0.845, 0.900, 0.935]
    ax = axes[2]
    bar_colors = [RED if value <= 0.6 else GREEN for value in wins]
    bars = ax.bar(labels, wins, color=bar_colors, width=0.62, zorder=2)
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("paired fake win", color=INK)
    ax.set_title("Same-content paired wins", color=INK, fontsize=10, loc="left", pad=8)
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, wins):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    style(ax)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(HERE / "fig2_external_failure.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "fig2_external_failure.pdf", bbox_inches="tight", facecolor="white")
    print("wrote fig2_external_failure")


def figure_adaptation() -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    seen = [(0.0, 0.150), (4.0, 0.454), (5.0, 0.508)]
    held = [(0.0, 0.130), (4.0, 0.411), (5.0, 0.470)]
    for points, label, color, marker, offsets in (
        (seen, "seen generators", BLUE, "o", [(-12, 22), (-32, 7), (6, 4)]),
        (held, "held-out generators", GREEN, "s", [(6, -11), (6, -11), (6, -11)]),
    ):
        xs = [p[0] for p in points]
        ys = [100 * p[1] for p in points]
        ax.plot(xs, ys, color=color, marker=marker, linewidth=1.6, markersize=5, label=label, zorder=3)
        for x, y, target, offset in zip(xs, ys, (1, 5, 10), offsets):
            ax.annotate(
                f"target {target}%",
                (x, y),
                textcoords="offset points",
                xytext=offset,
                fontsize=7,
                color=color,
            )
    ax.scatter([10.0], [34.1], color=RED, marker="X", s=55, zorder=4, label="default router (held-out)")
    ax.scatter([10.0], [35.7], color=RED, marker="X", s=55, zorder=4, facecolors="none", linewidth=1.2, label="default router (seen)")
    ax.scatter([1.0], [28.6], color=MUTED, marker="D", s=28, zorder=4, label="oracle @1% (held-out)")
    ax.scatter([1.0], [31.5], color=MUTED, marker="D", s=28, zorder=4, facecolors="none", linewidth=1.1, label="oracle @1% (seen)")
    ax.set_xlim(-0.5, 12)
    ax.set_ylim(0, 60)
    ax.set_xlabel("achieved test FPR (%)", color=INK)
    ax.set_ylabel("test TPR (%)", color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig3_target_adaptation.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "fig3_target_adaptation.pdf", bbox_inches="tight", facecolor="white")
    print("wrote fig3_target_adaptation")


if __name__ == "__main__":
    figure_external()
    figure_adaptation()
