"""Render the external and local CLIP/DINO comparison figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local",
        type=Path,
        default=REPO / "experiments/local_audit/wildfake_patch_5seed.json",
    )
    parser.add_argument(
        "--external",
        type=Path,
        default=REPO / "experiments/moe/clip_dino_external_audit.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "docs/figures/clip_dino_local_audit.png",
    )
    return parser.parse_args()


def _external_panel(ax, report: dict) -> None:
    order = [
        ("wildfake_test", "WildFake"),
        ("openfake_core_test", "OpenFake core"),
        ("openfake_reddit", "OpenFake Reddit"),
        ("cifake_clean_test", "CIFAKE 32px"),
        ("synthbuster_plus", "Synthbuster+"),
        ("stylegan3", "StyleGAN3"),
    ]
    methods = [
        ("clip_only", "CLIP", "#1f4e79"),
        ("dino_only", "DINO mean", "#c55a11"),
        ("fixed_mean", "Fixed 50:50", "#6b7c93"),
    ]
    positions = np.arange(len(order))
    width = 0.25
    for offset, (method, label, color) in zip(
        (-width, 0.0, width),
        methods,
        strict=True,
    ):
        values = [
            report["tests"][test]["methods"][method]["metrics"][
                "tpr_at_fpr_1pct"
            ]
            for test, _ in order
        ]
        ax.bar(
            positions + offset,
            values,
            width=width,
            label=label,
            color=color,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([label for _, label in order], rotation=28, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("TPR at 1% FPR")
    ax.set_title("External transfer", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=3, loc="upper right")


def _local_panel(ax, report: dict) -> None:
    methods = [
        ("clip", "CLIP", "#1f4e79"),
        ("dino_mean", "DINO mean", "#c55a11"),
        ("dino_patch_stats", "DINO patch stats", "#d49b25"),
        ("fixed_mean", "Fixed 50:50", "#6b7c93"),
        ("clip_plus_dino_mean", "CLIP + DINO mean", "#2e7d5b"),
        ("clip_plus_patch_stats", "CLIP + patch stats", "#7a5ea8"),
    ]
    labels = [label for _, label, _ in methods]
    values = [
        report["methods"][method]["all_real_macro"]["tpr_at_fpr_1pct"]["mean"]
        for method, _, _ in methods
    ]
    errors = [
        report["methods"][method]["all_real_macro"]["tpr_at_fpr_1pct"]["std"]
        for method, _, _ in methods
    ]
    colors = [color for _, _, color in methods]
    positions = np.arange(len(methods))
    ax.bar(
        positions,
        values,
        yerr=errors,
        capsize=3,
        color=colors,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Macro TPR at 1% FPR")
    ax.set_title(
        "WildFake same-dataset audit, 5 seeds",
        loc="left",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.2)
    for position, value in zip(positions, values, strict=True):
        ax.text(
            position,
            min(0.96, value + 0.025),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def main() -> int:
    args = parse_args()
    local = json.loads(args.local.read_text(encoding="utf-8"))
    external = json.loads(args.external.read_text(encoding="utf-8"))
    if local["protocol"]["uses_test_for_selection"]:
        raise ValueError("local audit reports test-set selection")
    if external["protocol"]["test_rows_used_for_selection"]:
        raise ValueError("external audit reports test-set selection")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(15.2, 5.8),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )
    _external_panel(axes[0], external)
    _local_panel(axes[1], local)
    fig.suptitle(
        "CLIP + DINOv2: useful same-domain evidence, unstable cross-domain gain",
        fontsize=15,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, facecolor="white")
    plt.close(fig)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
