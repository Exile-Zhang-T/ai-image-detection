import sys
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.selective import (
    coverage_at_threshold,
    coverage_by_class,
    select_abstain_threshold,
)


def test_higher_confidence_threshold_reduces_coverage():
    probs = np.array([0.51, 0.60, 0.90])
    low = coverage_at_threshold(probs, 0.55)
    high = coverage_at_threshold(probs, 0.80)
    assert high < low


def test_coverage_by_class_tracks_each_label():
    probabilities = np.array([0.9, 0.6, 0.4, 0.8])
    labels = np.array([1, 1, 0, 0])
    result = coverage_by_class(probabilities, labels, 0.7)
    assert result == {"coverage_ai": 0.5, "coverage_real": 0.5}


def test_threshold_selection_returns_smallest_satisfying_value():
    probabilities = np.array([0.99, 0.9, 0.8, 0.6, 0.51])
    labels = np.array([1, 1, 1, 0, 0])
    result = select_abstain_threshold(
        probabilities,
        labels,
        target_error=0.0,
        minimum_coverage=0.6,
    )
    assert result["satisfied"] is True
    assert result["threshold"] == pytest.approx(0.8)
    assert result["coverage"] == pytest.approx(0.6)
    assert result["answered_error"] == pytest.approx(0.0)


def test_threshold_selection_refuses_impossible_contract():
    probabilities = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 0, 1, 0])
    result = select_abstain_threshold(
        probabilities,
        labels,
        target_error=0.0,
        minimum_coverage=1.0,
    )
    assert result["satisfied"] is False
    assert result["threshold"] is None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_coverage_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        coverage_at_threshold(np.array([0.2, 0.8]), threshold)
