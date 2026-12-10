import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.evaluation import (
    coverage_risk_curve,
    family_bootstrap_delta,
    selective_metrics,
)
from aidetect.moe.complementarity import complementarity_against_clip


def test_tpr_uses_only_answered_ai_images():
    labels = np.array([1, 1, 0, 0])
    decisions = np.array(["ai", "abstain", "real", "real"])
    metrics = selective_metrics(labels, decisions)
    assert metrics["tpr_covered"] == 1.0
    assert metrics["coverage"] == 0.75
    assert metrics["end_to_end_tpr"] == 0.5


def test_selective_metrics_report_class_specific_coverage():
    labels = np.array([1, 1, 1, 0, 0])
    decisions = np.array(["ai", "abstain", "real", "abstain", "ai"])
    metrics = selective_metrics(labels, decisions)

    assert metrics["coverage_ai"] == 0.6666666666666666
    assert metrics["coverage_real"] == 0.5
    assert metrics["abstain_ai_rate"] == 0.3333333333333333
    assert metrics["abstain_real_rate"] == 0.5
    assert metrics["fpr_covered"] == 1.0
    assert metrics["end_to_end_fpr"] == 0.5


def test_family_bootstrap_is_paired_and_deterministic():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    generators = np.array(
        ["real_a", "real_a", "real_b", "real_b", "fake_a", "fake_a", "fake_b", "fake_b"]
    )
    baseline = np.array([0.4, 0.5, 0.3, 0.6, 0.2, 0.1, 0.55, 0.45])
    candidate = np.array([0.1, 0.2, 0.2, 0.3, 0.8, 0.9, 0.9, 0.95])

    first = family_bootstrap_delta(
        labels,
        baseline,
        candidate,
        generators,
        metric="auroc",
        draws=100,
        seed=3,
    )
    second = family_bootstrap_delta(
        labels,
        baseline,
        candidate,
        generators,
        metric="auroc",
        draws=100,
        seed=3,
    )

    assert first == second
    assert first["delta"] > 0
    assert first["ci95_low"] > 0
    assert first["draws_requested"] == 100


def test_coverage_risk_curve_is_monotonic_in_coverage():
    labels = np.array([1, 1, 0, 0, 1, 0])
    scores = np.array([0.95, 0.55, 0.45, 0.9, 0.6, 0.2])
    curve = coverage_risk_curve(labels, scores, max_points=4)

    assert curve
    assert len(curve) <= 4
    coverages = [row["coverage"] for row in curve]
    assert coverages == sorted(coverages, reverse=True)
    assert all(0.0 <= row["coverage"] <= 1.0 for row in curve)
    assert all(row["answered_error"] is None or row["answered_error"] >= 0 for row in curve)


def test_external_style_map_reports_every_candidate_against_clip():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = {
        "clip_only": np.array([0.9, 0.2, 0.1, 0.05, 0.8, 0.6, 0.3, 0.2]),
        "dino_only": np.array([0.1, 0.2, 0.3, 0.05, 0.9, 0.7, 0.4, 0.2]),
        "fixed_mean": np.array([0.5, 0.2, 0.2, 0.05, 0.85, 0.65, 0.35, 0.2]),
    }

    result = complementarity_against_clip(labels, scores)

    assert set(result) == {"dino_only", "fixed_mean"}
    assert result["fixed_mean"]["rows"] == 8
    assert "clip_missed_ai_fixed" in result["fixed_mean"]
