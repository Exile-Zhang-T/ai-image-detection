"""Metrics used consistently across experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """TPR at a fixed FPR, computed from the ROC curve."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Classification metrics for probabilities in [0, 1].

    AUROC is rank-based and would accept arbitrary scores, but Brier score,
    accuracy and F1 require calibrated probabilities, so the contract is
    probability-valued input.
    """
    pred = (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, scores)) if len(set(y_true)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_true, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_fpr_0_1pct": tpr_at_fpr(y_true, scores, 0.001),
    }
