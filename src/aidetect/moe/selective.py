"""Coverage-risk selection for calibrated abstention."""

from __future__ import annotations

import numpy as np


def _probabilities(values) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must be between 0 and 1")
    return probabilities


def _threshold(value: float) -> float:
    threshold = float(value)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    return threshold


def coverage_at_threshold(probabilities, threshold: float) -> float:
    """Return the fraction whose confidence meets the threshold."""

    probabilities = _probabilities(probabilities)
    threshold = _threshold(threshold)
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    return float(np.mean(confidence >= threshold))


def coverage_by_class(probabilities, labels, threshold: float) -> dict[str, float]:
    """Report answered fractions separately for AI and Real inputs."""

    probabilities = _probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != probabilities.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must align with probabilities and be binary")
    threshold = _threshold(threshold)
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    answered = confidence >= threshold
    return {
        "coverage_ai": float(np.mean(answered[labels == 1]))
        if np.any(labels == 1)
        else float("nan"),
        "coverage_real": float(np.mean(answered[labels == 0]))
        if np.any(labels == 0)
        else float("nan"),
    }


def select_abstain_threshold(
    probabilities,
    labels,
    *,
    target_error: float,
    minimum_coverage: float,
) -> dict:
    """Find the lowest confidence threshold meeting the calibration contract."""

    probabilities = _probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != probabilities.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must align with probabilities and be binary")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("calibration labels must contain Real and AI examples")
    target_error = float(target_error)
    minimum_coverage = float(minimum_coverage)
    if not np.isfinite(target_error) or not 0.0 <= target_error <= 1.0:
        raise ValueError("target_error must be finite and in [0, 1]")
    if not np.isfinite(minimum_coverage) or not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be finite and in [0, 1]")

    confidence = np.maximum(probabilities, 1.0 - probabilities)
    correct = (probabilities >= 0.5).astype(np.int64) == labels
    thresholds = np.unique(np.r_[0.5, confidence])
    for threshold in thresholds:
        answered = confidence >= threshold
        coverage = float(np.mean(answered))
        if coverage < minimum_coverage:
            continue
        answered_error = (
            float(1.0 - np.mean(correct[answered]))
            if np.any(answered)
            else 1.0
        )
        if answered_error <= target_error:
            return {
                "threshold": float(threshold),
                "coverage": coverage,
                "answered_error": answered_error,
                "satisfied": True,
                **coverage_by_class(probabilities, labels, threshold),
            }

    return {
        "threshold": None,
        "coverage": None,
        "answered_error": None,
        "satisfied": False,
    }
