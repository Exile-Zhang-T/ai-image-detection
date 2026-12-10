"""Evaluation helpers for full-set and answered-set detector performance."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from aidetect.eval.metrics import tpr_at_fpr


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def selective_metrics(labels, decisions) -> dict:
    """Compute end-to-end and answered-set metrics without denominator reuse."""

    labels = np.asarray(labels, dtype=np.int64)
    decisions = np.asarray(decisions).astype(str)
    if labels.ndim != 1 or labels.shape != decisions.shape:
        raise ValueError("labels and decisions must be aligned one-dimensional arrays")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only 0=Real and 1=AI")
    if not np.isin(decisions, ["ai", "real", "abstain"]).all():
        raise ValueError("decisions must be ai, real or abstain")

    ai = labels == 1
    real = labels == 0
    answered = decisions != "abstain"
    answered_ai = answered & ai
    answered_real = answered & real
    correct_ai = answered & ai & (decisions == "ai")
    false_ai = answered & real & (decisions == "ai")
    answered_count = int(np.sum(answered))
    answered_errors = int(
        np.sum(answered_ai & (decisions == "real"))
        + np.sum(answered_real & (decisions == "ai"))
    )
    return {
        "coverage": float(np.mean(answered)),
        "coverage_ai": _ratio(int(np.sum(answered_ai)), int(np.sum(ai))),
        "coverage_real": _ratio(int(np.sum(answered_real)), int(np.sum(real))),
        "abstain_ai_rate": _ratio(int(np.sum(ai & ~answered)), int(np.sum(ai))),
        "abstain_real_rate": _ratio(
            int(np.sum(real & ~answered)), int(np.sum(real))
        ),
        "tpr_covered": _ratio(int(np.sum(correct_ai)), int(np.sum(answered_ai))),
        "fpr_covered": _ratio(int(np.sum(false_ai)), int(np.sum(answered_real))),
        "end_to_end_tpr": _ratio(int(np.sum(correct_ai)), int(np.sum(ai))),
        "end_to_end_fpr": _ratio(int(np.sum(false_ai)), int(np.sum(real))),
        "answered_error": _ratio(answered_errors, answered_count),
        "counts": {
            "total": int(labels.size),
            "answered": answered_count,
            "abstain": int(np.sum(~answered)),
            "ai": int(np.sum(ai)),
            "real": int(np.sum(real)),
        },
    }


def coverage_risk_curve(
    labels,
    scores,
    *,
    max_points: int = 101,
) -> list[dict]:
    """Return whole-system and answered-set metrics across confidence cutoffs."""

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be aligned one-dimensional arrays")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only 0=Real and 1=AI")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be finite probabilities")
    if max_points < 2:
        raise ValueError("max_points must be at least two")

    confidence = np.maximum(scores, 1.0 - scores)
    raw_decisions = np.where(scores >= 0.5, "ai", "real")
    curve = []
    unique_thresholds = np.unique(confidence)
    if unique_thresholds.size > max_points:
        positions = np.linspace(
            0,
            unique_thresholds.size - 1,
            int(max_points),
        ).round().astype(np.int64)
        thresholds = np.unique(unique_thresholds[positions])
    else:
        thresholds = unique_thresholds
    for threshold in thresholds:
        decisions = np.where(confidence >= threshold, raw_decisions, "abstain")
        metrics = selective_metrics(labels, decisions)
        curve.append({"confidence_threshold": float(threshold), **metrics})
    return curve


def _metric(name: str, labels: np.ndarray, scores: np.ndarray) -> float:
    if name == "auroc":
        return float(roc_auc_score(labels, scores))
    if name == "tpr_at_fpr_1pct":
        return tpr_at_fpr(labels, scores, 0.01)
    raise ValueError("metric must be auroc or tpr_at_fpr_1pct")


def family_bootstrap_delta(
    labels,
    baseline_scores,
    candidate_scores,
    generators,
    *,
    metric: str,
    draws: int = 1000,
    seed: int = 0,
) -> dict:
    """Paired generator-family bootstrap for candidate-minus-baseline metric changes."""

    labels = np.asarray(labels, dtype=np.int64)
    baseline_scores = np.asarray(baseline_scores, dtype=np.float64)
    candidate_scores = np.asarray(candidate_scores, dtype=np.float64)
    generators = np.asarray(generators).astype(str)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not (
        labels.shape
        == baseline_scores.shape
        == candidate_scores.shape
        == generators.shape
    ):
        raise ValueError("labels, scores and generators must have the same shape")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both Real and AI examples")
    if draws <= 0:
        raise ValueError("draws must be positive")

    unique_generators = np.unique(generators)
    family_indices = [
        np.flatnonzero(generators == generator)
        for generator in unique_generators
    ]
    baseline_metric = _metric(metric, labels, baseline_scores)
    candidate_metric = _metric(metric, labels, candidate_scores)
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(int(draws)):
        sampled = rng.randint(0, len(unique_generators), size=len(unique_generators))
        indices = np.concatenate([family_indices[index] for index in sampled])
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) < 2:
            continue
        baseline_value = _metric(metric, sampled_labels, baseline_scores[indices])
        candidate_value = _metric(metric, sampled_labels, candidate_scores[indices])
        deltas.append(candidate_value - baseline_value)
    if not deltas:
        raise RuntimeError("no valid family bootstrap draws")
    deltas = np.asarray(deltas, dtype=np.float64)
    return {
        "metric": metric,
        "baseline": baseline_metric,
        "candidate": candidate_metric,
        "delta": candidate_metric - baseline_metric,
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "draws_requested": int(draws),
        "draws_completed": int(len(deltas)),
        "seed": int(seed),
    }
