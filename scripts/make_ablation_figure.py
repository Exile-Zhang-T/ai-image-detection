"""Render the paper-v1 GenImage shard-0 ablation figure.

The figure is deliberately limited to ADM and GLIDE: Seen is saturated near 0.99
and compresses the between-system differences that the ablation is about.

Input:  results/ablation_paper_v1.json
Output: paper/figures/fig_ablation_v1.pdf and .png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "ablation_paper_v1.json"
OUT_PDF = ROOT / "paper" / "figures" / "fig_ablation_v1.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig_ablation_v1.png"


def main() -> None:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    rows = payload["rows"]
    labels = [row["id"] for row in rows]
    adm = np.array([row["adm"]["mean"] for row in rows])
    adm_std = np.array([row["adm"]["std"] for row in rows])
    glide = np.array([row["glide"]["mean"] for row in rows])
    glide_std = np.array([row["glide"]["std"] for row in rows])

    x = np.arange(len(rows))
    width = 0.38

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 3.1), constrained_layout=True)
    b1 = ax.bar(
        x - width / 2,
        adm,
        width,
        yerr=adm_std,
        capsize=2.5,
        color="#4477AA",
        edgecolor="black",
        linewidth=0.5,
        label="ADM (unseen)",
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
    )
    b2 = ax.bar(
        x + width / 2,
        glide,
        width,
        yerr=glide_std,
        capsize=2.5,
        color="#EE6677",
        edgecolor="black",
        linewidth=0.5,
        label="GLIDE (unseen)",
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUROC (mean ± std over 5 seeds)")
    ax.set_ylim(0.65, 1.0)
    ax.set_yticks(np.arange(0.65, 1.01, 0.05))
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Make the concat row easy to find without changing the colour encoding.
    ax.axvspan(x[4] - 0.5, x[4] + 0.5, color="0.92", zorder=0)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
