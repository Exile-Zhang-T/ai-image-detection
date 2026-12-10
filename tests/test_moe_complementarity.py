import sys
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.complementarity import (  # noqa: E402
    complementarity_at_fpr,
    decision_complementarity,
    threshold_at_fpr,
)


def test_decision_complementarity_counts_fixes_and_regressions():
    labels = np.array([0, 0, 1, 1])
    baseline_ai = np.array([False, True, True, False])
    candidate_ai = np.array([False, False, True, True])

    result = decision_complementarity(labels, baseline_ai, candidate_ai)

    assert result["baseline_false_positives"] == 1
    assert result["baseline_false_negatives"] == 1
    assert result["candidate_false_positives"] == 0
    assert result["candidate_false_negatives"] == 0
    assert result["clip_missed_ai_fixed"] == 1
    assert result["clip_false_alarm_real_fixed"] == 1
    assert result["clip_correct_real_regressed"] == 0
    assert result["net_error_reduction"] == 2


def test_decision_complementarity_rejects_unknown_labels():
    with pytest.raises(ValueError, match="binary"):
        decision_complementarity(
            np.array([0, 2]),
            np.array([False, True]),
            np.array([False, True]),
        )


def test_threshold_at_fpr_does_not_exceed_target():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.90, 0.20, 0.10, 0.05, 0.80, 0.60, 0.30, 0.20])

    threshold = threshold_at_fpr(labels, scores, target_fpr=0.01)
    decisions = scores >= threshold
    false_positive_rate = np.mean(decisions[labels == 0])

    assert false_positive_rate <= 0.01


def test_complementarity_at_fpr_reports_aligned_operating_points():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.90, 0.20, 0.10, 0.05, 0.80, 0.60, 0.30, 0.20])

    audit = complementarity_at_fpr(labels, scores, scores)

    assert audit["rows"] == 8
    assert audit["baseline_fpr"] <= 0.01
    assert audit["candidate_fpr"] <= 0.01
    assert audit["baseline_tpr"] == audit["candidate_tpr"]
    assert audit["clip_missed_ai_fixed"] == 0
    assert audit["clip_correct_real_regressed"] == 0


def test_complementarity_rejects_misaligned_arrays():
    labels = np.array([0, 1])

    with pytest.raises(ValueError, match="aligned"):
        complementarity_at_fpr(
            labels,
            np.array([0.2]),
            np.array([0.3, 0.4]),
        )


def test_threshold_requires_both_classes_and_target_in_range():
    with pytest.raises(ValueError, match="both Real and AI"):
        threshold_at_fpr(
            np.array([0, 0]),
            np.array([0.1, 0.2]),
        )
    with pytest.raises(ValueError, match="target_fpr"):
        threshold_at_fpr(
            np.array([0, 1]),
            np.array([0.1, 0.2]),
            target_fpr=1.1,
        )
