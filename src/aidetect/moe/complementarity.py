"""Fixed-FPR diagnostics for whether one detector fixes another detector's errors."""

from __future__ import annotations

import numpy as np


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _binary_labels(labels) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary with 0=Real and 1=AI")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both Real and AI examples")
    return labels


def _scores(scores, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != expected_shape:
        raise ValueError(f"{name} must be aligned with labels")
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} must be finite")
    return scores


def _decisions(decisions, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    decisions = np.asarray(decisions)
    if decisions.shape != expected_shape:
        raise ValueError(f"{name} must be aligned with labels")
    if decisions.dtype != np.bool_:
        raise TypeError(f"{name} must contain booleans")
    return decisions


def threshold_at_fpr(
    labels,
    scores,
    *,
    target_fpr: float = 0.01,
) -> float:
    """Return a finite threshold whose empirical Real FPR does not exceed target."""

    labels = _binary_labels(labels)
    scores = _scores(scores, labels.shape, "scores")
    target_fpr = float(target_fpr)
    if not np.isfinite(target_fpr) or not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be finite and in [0, 1)")

    real_scores = np.sort(scores[labels == 0])
    allowed_false_positives = int(np.floor(target_fpr * real_scores.size))
    threshold_index = real_scores.size - allowed_false_positives - 1
    return float(np.nextafter(real_scores[threshold_index], np.inf))


def decision_complementarity(labels, baseline_ai, candidate_ai) -> dict:
    """Count how one detector changes another detector's binary errors."""

    labels = _binary_labels(labels)
    baseline_ai = _decisions(baseline_ai, labels.shape, "baseline_ai")
    candidate_ai = _decisions(candidate_ai, labels.shape, "candidate_ai")

    real = labels == 0
    ai = labels == 1
    baseline_errors = int(np.sum(baseline_ai != ai))
    candidate_errors = int(np.sum(candidate_ai != ai))
    result = {
        "rows": int(labels.size),
        "real_rows": int(np.sum(real)),
        "ai_rows": int(np.sum(ai)),
        "baseline_false_positives": int(np.sum(real & baseline_ai)),
        "baseline_false_negatives": int(np.sum(ai & ~baseline_ai)),
        "candidate_false_positives": int(np.sum(real & candidate_ai)),
        "candidate_false_negatives": int(np.sum(ai & ~candidate_ai)),
        "clip_missed_ai_fixed": int(np.sum(ai & ~baseline_ai & candidate_ai)),
        "clip_correct_ai_regressed": int(np.sum(ai & baseline_ai & ~candidate_ai)),
        "clip_false_alarm_real_fixed": int(np.sum(real & baseline_ai & ~candidate_ai)),
        "clip_correct_real_regressed": int(np.sum(real & ~baseline_ai & candidate_ai)),
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "net_error_reduction": baseline_errors - candidate_errors,
    }
    result.update(
        {
            "baseline_tpr": _ratio(
                int(np.sum(ai & baseline_ai)),
                int(np.sum(ai)),
            ),
            "baseline_fpr": _ratio(
                int(np.sum(real & baseline_ai)),
                int(np.sum(real)),
            ),
            "candidate_tpr": _ratio(
                int(np.sum(ai & candidate_ai)),
                int(np.sum(ai)),
            ),
            "candidate_fpr": _ratio(
                int(np.sum(real & candidate_ai)),
                int(np.sum(real)),
            ),
            "clip_error_recovery_rate": _ratio(
                result["clip_missed_ai_fixed"]
                + result["clip_false_alarm_real_fixed"],
                baseline_errors,
            ),
            "clip_correct_regression_rate": _ratio(
                result["clip_correct_ai_regressed"]
                + result["clip_correct_real_regressed"],
                int(labels.size) - baseline_errors,
            ),
        }
    )
    return result


def complementarity_at_fpr(
    labels,
    baseline_scores,
    candidate_scores,
    *,
    target_fpr: float = 0.01,
) -> dict:
    """Compare two score sets at their own empirical fixed-FPR thresholds."""

    labels = _binary_labels(labels)
    baseline_scores = _scores(
        baseline_scores,
        labels.shape,
        "baseline_scores",
    )
    candidate_scores = _scores(
        candidate_scores,
        labels.shape,
        "candidate_scores",
    )
    baseline_threshold = threshold_at_fpr(
        labels,
        baseline_scores,
        target_fpr=target_fpr,
    )
    candidate_threshold = threshold_at_fpr(
        labels,
        candidate_scores,
        target_fpr=target_fpr,
    )
    audit = decision_complementarity(
        labels,
        baseline_scores >= baseline_threshold,
        candidate_scores >= candidate_threshold,
    )
    return {
        "target_fpr": float(target_fpr),
        "baseline_threshold": baseline_threshold,
        "candidate_threshold": candidate_threshold,
        **audit,
    }


def complementarity_against_clip(
    labels,
    scores_by_method: dict[str, np.ndarray],
    *,
    target_fpr: float = 0.01,
) -> dict:
    """Compare every external candidate to the common CLIP baseline."""

    if "clip_only" not in scores_by_method:
        raise ValueError("scores_by_method must contain clip_only")
    labels = _binary_labels(labels)
    baseline = _scores(
        scores_by_method["clip_only"],
        labels.shape,
        "clip_only scores",
    )
    result = {}
    for method, candidate in scores_by_method.items():
        if method == "clip_only":
            continue
        result[str(method)] = complementarity_at_fpr(
            labels,
            baseline,
            _scores(candidate, labels.shape, f"{method} scores"),
            target_fpr=target_fpr,
        )
    return result
