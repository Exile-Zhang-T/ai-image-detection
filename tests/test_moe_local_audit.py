import sys
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.local_audit import evaluate_feature_spaces  # noqa: E402


def synthetic_features():
    rng = np.random.RandomState(7)
    generators = np.repeat(
        np.array(["real_a", "real_b", "fake_a", "fake_b"]),
        12,
    )
    conditions = np.tile(np.repeat(np.array(["native", "jpeg"]), 6), 4)
    labels = np.repeat(np.array([0, 0, 1, 1]), 12)
    group_effect = np.repeat(np.arange(4), 12)[:, None] * 0.15
    label_effect = labels[:, None] * 0.8
    clip = rng.normal(size=(48, 4)) + group_effect + label_effect
    dino_mean = (
        rng.normal(size=(48, 4))
        + group_effect * 0.5
        + label_effect * 0.5
    )
    patch_statistics = (
        rng.normal(size=(48, 6))
        + group_effect * 0.3
        + label_effect * 0.3
    )
    return (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
    )


def test_local_audit_keeps_all_required_comparators():
    (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
    ) = synthetic_features()

    result = evaluate_feature_spaces(
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
        seeds=(0,),
        c_grid=(0.1,),
        bootstrap_draws=10,
    )

    assert set(result["methods"]) == {
        "clip",
        "dino_mean",
        "dino_patch_stats",
        "fixed_mean",
        "clip_plus_dino_mean",
        "clip_plus_patch_stats",
    }
    assert result["protocol"]["uses_test_for_selection"] is False
    assert result["protocol"]["label_semantics"] == {"0": "real", "1": "ai"}
    assert result["row_counts"]["rows"] == 48
    assert len(result["methods"]["clip"]["per_seed"]) == 1


def test_local_audit_reports_all_real_and_matched_real_macros():
    (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
    ) = synthetic_features()

    result = evaluate_feature_spaces(
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
        seeds=(0,),
        c_grid=(0.1,),
        bootstrap_draws=10,
    )

    for method in result["methods"].values():
        assert "all_real_macro" in method
        assert "matched_real_macro" in method
        assert "auroc" in method["all_real_macro"]
        assert "tpr_at_fpr_1pct" in method["all_real_macro"]
        assert "auroc" in method["matched_real_macro"]
        assert "tpr_at_fpr_1pct" in method["matched_real_macro"]


def test_local_audit_rejects_misaligned_features():
    (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
    ) = synthetic_features()

    with pytest.raises(ValueError, match="row counts"):
        evaluate_feature_spaces(
            clip[:-1],
            dino_mean,
            patch_statistics,
            labels,
            generators,
            conditions,
            seeds=(0,),
            c_grid=(0.1,),
            bootstrap_draws=10,
        )


def test_local_audit_requires_both_classes_in_each_split():
    (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        generators,
        conditions,
    ) = synthetic_features()

    with pytest.raises(ValueError, match="both classes"):
        evaluate_feature_spaces(
            clip,
            dino_mean,
            patch_statistics,
            np.zeros_like(labels),
            generators,
            conditions,
            seeds=(0,),
            c_grid=(0.1,),
            bootstrap_draws=10,
        )
