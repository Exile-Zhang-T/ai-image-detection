import sys
from pathlib import Path

import numpy as np
import pytest
import torch


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.gate import (
    GATE_FEATURE_NAMES,
    GATE_SCORE_FEATURE_NAMES,
    ResidualLogisticGate,
    FixedMeanFusion,
    GlobalWeightFusion,
    MLPResidualGate,
    ScoreStackerFusion,
    balanced_sample_weights,
    build_gate_features,
    clip_residual_lambda,
    fit_global_weight,
    fit_residual_logistic_gate,
    fit_score_stacker,
    residual_combine,
)


def test_fixed_mean_uses_half_weight():
    model = FixedMeanFusion()
    result = model.predict(np.array([0.8]), np.array([0.4]))
    np.testing.assert_allclose(result, [0.6])


def test_residual_zero_returns_clip():
    result = residual_combine(
        p_clip=np.array([0.7]),
        p_dino=np.array([0.2]),
        lam=np.array([0.0]),
    )
    np.testing.assert_allclose(result, [0.7])


def test_global_weight_endpoints_match_simple_fusions():
    p_clip = np.array([0.8, 0.2])
    p_dino = np.array([0.2, 0.4])
    np.testing.assert_allclose(
        GlobalWeightFusion(0.0).predict(p_clip, p_dino),
        p_clip,
    )
    np.testing.assert_allclose(
        GlobalWeightFusion(0.5).predict(p_clip, p_dino),
        FixedMeanFusion().predict(p_clip, p_dino),
    )


def test_score_stacker_clip_only_weight_is_identity():
    p_clip = np.array([0.1, 0.7, 0.9])
    p_dino = np.array([0.9, 0.2, 0.1])
    result = ScoreStackerFusion([1.0, 0.0], 0.0).predict(p_clip, p_dino)
    np.testing.assert_allclose(result, p_clip)


def test_score_stacker_learns_aligned_branches():
    p_clip = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    p_dino = np.array([0.1, 0.05, 0.3, 0.7, 0.95, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])

    model = fit_score_stacker(
        p_clip,
        p_dino,
        labels,
        c_value=1.0,
        seed=0,
    )
    predictions = model.predict(p_clip, p_dino)

    assert np.all(predictions[labels == 1] > predictions[labels == 0])


@pytest.mark.parametrize("lam", [-0.1, 0.6, np.nan])
def test_global_weight_rejects_invalid_lambda(lam):
    with pytest.raises(ValueError, match="lambda"):
        GlobalWeightFusion(lam)


def test_score_stacker_rejects_wrong_coefficient_count():
    with pytest.raises(ValueError, match="two coefficients"):
        ScoreStackerFusion([1.0], 0.0)


def test_fusion_rejects_misaligned_probability_arrays():
    with pytest.raises(ValueError, match="same shape"):
        FixedMeanFusion().predict(np.array([0.8]), np.array([0.4, 0.5]))

    with pytest.raises(ValueError, match="same shape"):
        residual_combine(
            p_clip=np.array([0.8, 0.2]),
            p_dino=np.array([0.4, 0.6]),
            lam=np.array([0.1]),
        )


def test_residual_lambda_is_bounded():
    raw = np.array([-100.0, 0.0, 100.0])
    lam = clip_residual_lambda(raw, upper=0.5)
    assert np.all(lam >= 0.0)
    assert np.all(lam <= 0.5)


def test_gate_feature_contract_has_no_identifiers():
    forbidden = {"dataset_id", "generator_id", "split_id"}
    assert forbidden.isdisjoint(GATE_FEATURE_NAMES)
    assert GATE_SCORE_FEATURE_NAMES == GATE_FEATURE_NAMES[:5]


def test_gate_features_support_score_only_and_full_modes():
    p_clip = np.array([0.8, 0.2])
    p_dino = np.array([0.6, 0.4])
    quality = np.array([[1.0, 0.2, 0.3], [2.0, 0.4, 0.5]])

    score_only = build_gate_features(p_clip, p_dino)
    full = build_gate_features(p_clip, p_dino, quality_features=quality)

    assert score_only.feature_names == GATE_SCORE_FEATURE_NAMES
    assert score_only.values.shape == (2, 5)
    assert full.feature_names == GATE_FEATURE_NAMES
    assert full.values.shape == (2, 8)
    assert np.isfinite(full.values).all()


def test_global_weight_fit_prefers_more_reliable_dino_signal():
    p_clip = np.full(20, 0.5)
    labels = np.repeat([0, 1], 10)
    p_dino = np.where(labels == 1, 0.9, 0.1)
    lam = fit_global_weight(p_clip, p_dino, labels)
    assert lam >= 0.4


def test_balanced_weights_equalize_domain_and_class_cells():
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1])
    domains = np.array(
        ["a", "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "b"]
    )
    weights = balanced_sample_weights(labels, domains)

    totals = {}
    for label in (0, 1):
        for domain in ("a", "b"):
            key = (int(label), str(domain))
            totals[key] = float(np.sum(weights[(labels == label) & (domains == domain)]))
    np.testing.assert_allclose(list(totals.values()), [1.0] * 4)


def test_residual_gate_fit_learns_bounded_per_image_weights():
    labels = np.repeat([0, 1], 30)
    p_clip = np.where(labels == 1, 0.65, 0.35)
    p_dino = np.where(labels == 1, 0.95, 0.05)
    base = build_gate_features(p_clip, p_dino)
    features = base.values.copy()
    features[:, 2] += np.where(labels == 1, 0.8, -0.8)

    gate = fit_residual_logistic_gate(
        features,
        p_clip,
        p_dino,
        labels,
        feature_names=base.feature_names,
        c_value=1.0,
        upper=0.5,
        seed=0,
    )
    predictions = gate.predict(p_clip, p_dino, features)
    before = np.mean((p_clip - labels) ** 2)
    after = np.mean((predictions - labels) ** 2)

    assert isinstance(gate, ResidualLogisticGate)
    assert after <= before
    lam = gate.predict_lambda(features)
    assert np.all((lam >= 0.0) & (lam <= 0.5))


def test_mlp_gate_is_deterministic_on_cpu():
    x = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.0, 0.0]])
    first = MLPResidualGate(
        input_dim=8,
        hidden_dim=16,
        seed=7,
        upper=0.5,
    )
    second = MLPResidualGate(
        input_dim=8,
        hidden_dim=16,
        seed=7,
        upper=0.5,
    )
    first.eval()
    second.eval()
    with torch.no_grad():
        a = first(x)
        b = second(x)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
