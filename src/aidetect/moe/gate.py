"""Pure score-combination baselines and deterministic stackers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression


MAX_DINO_CORRECTION = 0.5
GATE_SCORE_FEATURE_NAMES = (
    "clip_logit",
    "dino_logit",
    "branch_disagreement",
    "clip_entropy",
    "dino_entropy",
)
GATE_QUALITY_FEATURE_NAMES = (
    "high_frequency_energy",
    "blur_score",
    "jpeg_blockiness_score",
)
GATE_FEATURE_NAMES = GATE_SCORE_FEATURE_NAMES + GATE_QUALITY_FEATURE_NAMES


@dataclass(frozen=True)
class GateFeatureSet:
    feature_names: tuple[str, ...]
    values: np.ndarray


def _sigmoid(values) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def _logit(probabilities) -> np.ndarray:
    probabilities = np.clip(
        np.asarray(probabilities, dtype=np.float64),
        1e-12,
        1.0 - 1e-12,
    )
    return np.log(probabilities / (1.0 - probabilities))


def _probability_pair(p_clip, p_dino) -> tuple[np.ndarray, np.ndarray]:
    p_clip = np.asarray(p_clip, dtype=np.float64)
    p_dino = np.asarray(p_dino, dtype=np.float64)
    if p_clip.shape != p_dino.shape:
        raise ValueError("probability arrays must have the same shape")
    if p_clip.ndim != 1:
        raise ValueError("probability arrays must be one-dimensional")
    if not np.isfinite(p_clip).all() or not np.isfinite(p_dino).all():
        raise ValueError("probability arrays must be finite")
    if np.any((p_clip < 0.0) | (p_clip > 1.0)):
        raise ValueError("CLIP probabilities must be between 0 and 1")
    if np.any((p_dino < 0.0) | (p_dino > 1.0)):
        raise ValueError("DINO probabilities must be between 0 and 1")
    return p_clip, p_dino


def _binary_entropy(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return -(
        probabilities * np.log(probabilities)
        + (1.0 - probabilities) * np.log(1.0 - probabilities)
    )


def build_gate_features(
    p_clip,
    p_dino,
    *,
    quality_features=None,
) -> GateFeatureSet:
    """Build score-only features or the full eight-column reliability contract."""

    p_clip, p_dino = _probability_pair(p_clip, p_dino)
    clip_logit = _logit(p_clip)
    dino_logit = _logit(p_dino)
    score_features = np.column_stack(
        [
            clip_logit,
            dino_logit,
            np.abs(clip_logit - dino_logit),
            _binary_entropy(p_clip),
            _binary_entropy(p_dino),
        ]
    )
    if quality_features is None:
        return GateFeatureSet(GATE_SCORE_FEATURE_NAMES, score_features)

    quality_features = np.asarray(quality_features, dtype=np.float64)
    if quality_features.shape != (len(p_clip), 3):
        raise ValueError("quality_features must have shape (N, 3)")
    if not np.isfinite(quality_features).all():
        raise ValueError("quality_features contains non-finite values")
    return GateFeatureSet(
        GATE_FEATURE_NAMES,
        np.column_stack([score_features, quality_features]),
    )


def balanced_sample_weights(labels, domains=None) -> np.ndarray:
    """Give every domain-by-class cell equal total weight."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be a binary one-dimensional array")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both Real and AI examples")
    if domains is None:
        domains = np.zeros(labels.shape, dtype=np.int64)
    else:
        domains = np.asarray(domains).astype(str, copy=False)
        if labels.shape != domains.shape:
            raise ValueError("labels and domains must have the same shape")
        if np.any(domains == ""):
            raise ValueError("domains must not contain empty values")

    weights = np.zeros(labels.shape, dtype=np.float64)
    for domain in np.unique(domains):
        for label in (0, 1):
            cell = (domains == domain) & (labels == label)
            count = int(np.sum(cell))
            if count == 0:
                raise ValueError(
                    f"domain {domain!r} does not contain both Real and AI examples"
                )
            weights[cell] = 1.0 / count
    return weights


def _weighted_bce(labels: np.ndarray, probabilities: np.ndarray, weights) -> float:
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    losses = -(
        labels * np.log(probabilities)
        + (1 - labels) * np.log(1.0 - probabilities)
    )
    return float(np.average(losses, weights=weights))


def fit_global_weight(
    p_clip,
    p_dino,
    labels,
    *,
    sample_weight=None,
    upper: float = MAX_DINO_CORRECTION,
    grid_size: int = 101,
) -> float:
    """Choose one bounded CLIP-first correction weight by weighted BCE."""

    p_clip, p_dino = _probability_pair(p_clip, p_dino)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != p_clip.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must align and contain both Real and AI examples")
    if not 0.0 < upper <= MAX_DINO_CORRECTION:
        raise ValueError("upper must be in (0, 0.5]")
    if grid_size < 2:
        raise ValueError("grid_size must be at least two")
    if sample_weight is None:
        sample_weight = balanced_sample_weights(labels)
    else:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != labels.shape:
            raise ValueError("sample weights must align with labels")
        if not np.isfinite(sample_weight).all() or np.any(sample_weight < 0):
            raise ValueError("sample weights must be finite and non-negative")

    candidates = np.linspace(0.0, float(upper), int(grid_size))
    losses = [
        _weighted_bce(
            labels,
            p_clip + lam * (p_dino - p_clip),
            sample_weight,
        )
        for lam in candidates
    ]
    return float(candidates[int(np.argmin(losses))])


def clip_residual_lambda(raw_logit, upper: float = MAX_DINO_CORRECTION) -> np.ndarray:
    """Map an unconstrained logit to the bounded DINO correction range."""

    if not np.isfinite(upper) or not 0.0 < upper <= MAX_DINO_CORRECTION:
        raise ValueError("upper must be finite and in (0, 0.5]")
    raw_logit = np.asarray(raw_logit, dtype=np.float64)
    if not np.isfinite(raw_logit).all():
        raise ValueError("raw_logit must be finite")
    lam = 0.5 * (1.0 + np.tanh(raw_logit))
    return np.clip(lam, 0.0, upper)


class FixedMeanFusion:
    """Average two AI probabilities with fixed equal weights."""

    def predict(self, p_clip, p_dino) -> np.ndarray:
        p_clip, p_dino = _probability_pair(p_clip, p_dino)
        return 0.5 * (p_clip + p_dino)


class GlobalWeightFusion:
    """CLIP-first correction with one learned weight for all images."""

    def __init__(self, lam: float):
        self.lam = float(lam)
        if not np.isfinite(self.lam) or not 0.0 <= self.lam <= MAX_DINO_CORRECTION:
            raise ValueError("lambda must be finite and in [0, 0.5]")

    def predict(self, p_clip, p_dino) -> np.ndarray:
        p_clip, p_dino = _probability_pair(p_clip, p_dino)
        return p_clip + self.lam * (p_dino - p_clip)


class ResidualLogisticGate:
    """Per-image bounded DINO correction driven by a linear feature logit."""

    def __init__(
        self,
        coef,
        intercept: float,
        *,
        upper: float = MAX_DINO_CORRECTION,
        feature_names=GATE_FEATURE_NAMES,
    ):
        self.coef = np.asarray(coef, dtype=np.float64).reshape(-1)
        self.feature_names = tuple(feature_names)
        if self.coef.shape != (len(self.feature_names),):
            raise ValueError("gate coefficients must match feature_names")
        if not np.isfinite(self.coef).all():
            raise ValueError("gate coefficients must be finite")
        self.intercept = float(intercept)
        if not np.isfinite(self.intercept):
            raise ValueError("gate intercept must be finite")
        self.upper = float(upper)
        if not np.isfinite(self.upper) or not 0.0 < self.upper <= MAX_DINO_CORRECTION:
            raise ValueError("upper must be finite and in (0, 0.5]")

    def predict_lambda(self, gate_features) -> np.ndarray:
        features = np.asarray(gate_features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != len(self.feature_names):
            raise ValueError("gate_features shape does not match feature_names")
        if not np.isfinite(features).all():
            raise ValueError("gate_features contains non-finite values")
        return clip_residual_lambda(
            features @ self.coef + self.intercept,
            upper=self.upper,
        )

    def predict(self, p_clip, p_dino, gate_features) -> np.ndarray:
        return residual_combine(
            p_clip,
            p_dino,
            self.predict_lambda(gate_features),
        )


class MLPResidualGate(torch.nn.Module):
    """Small deterministic per-image gate for the bounded DINO correction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        seed: int,
        upper: float,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if not np.isfinite(upper) or not 0.0 < upper <= MAX_DINO_CORRECTION:
            raise ValueError("upper must be finite and in (0, 0.5]")
        torch.manual_seed(int(seed))
        self.upper = float(upper)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(int(input_dim), int(hidden_dim)),
            torch.nn.ReLU(),
            torch.nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x) -> torch.Tensor:
        raw = self.net(x).squeeze(-1)
        lam = 0.5 * (1.0 + torch.tanh(raw))
        return lam.clamp(0.0, self.upper)

    def predict(self, p_clip, p_dino, gate_features) -> np.ndarray:
        gate_features = np.asarray(gate_features, dtype=np.float32)
        if gate_features.ndim != 2:
            raise ValueError("gate_features must be two-dimensional")
        with torch.no_grad():
            lam = self(torch.from_numpy(gate_features)).cpu().numpy()
        return residual_combine(p_clip, p_dino, lam)


class ScoreStackerFusion:
    """Linear meta-classifier over the two branch logits."""

    def __init__(self, coef, intercept: float):
        self.coef = np.asarray(coef, dtype=np.float64).reshape(-1)
        if self.coef.shape != (2,):
            raise ValueError("score stacker requires exactly two coefficients")
        if not np.isfinite(self.coef).all():
            raise ValueError("score stacker coefficients must be finite")
        self.intercept = float(intercept)
        if not np.isfinite(self.intercept):
            raise ValueError("score stacker intercept must be finite")

    def predict(self, p_clip, p_dino) -> np.ndarray:
        p_clip, p_dino = _probability_pair(p_clip, p_dino)
        logits = np.column_stack([_logit(p_clip), _logit(p_dino)])
        return _sigmoid(logits @ self.coef + self.intercept)


def fit_score_stacker(
    p_clip,
    p_dino,
    labels,
    *,
    c_value: float = 0.01,
    sample_weight=None,
    seed: int = 0,
) -> ScoreStackerFusion:
    """Fit a domain-weighted logistic stacker on out-of-fold probabilities."""

    p_clip, p_dino = _probability_pair(p_clip, p_dino)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != p_clip.shape:
        raise ValueError("labels must align with probabilities")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both Real and AI examples")
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError("C must be positive and finite")

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != labels.shape:
            raise ValueError("sample weights must align with labels")
        if not np.isfinite(sample_weight).all() or np.any(sample_weight < 0):
            raise ValueError("sample weights must be finite and non-negative")

    logits = np.column_stack([_logit(p_clip), _logit(p_dino)])
    model = LogisticRegression(
        C=float(c_value),
        max_iter=4000,
        class_weight="balanced",
        random_state=seed,
    ).fit(logits, labels, sample_weight=sample_weight)
    return ScoreStackerFusion(
        coef=model.coef_[0],
        intercept=float(model.intercept_[0]),
    )


def fit_residual_logistic_gate(
    gate_features,
    p_clip,
    p_dino,
    labels,
    *,
    feature_names,
    c_value: float = 0.1,
    upper: float = MAX_DINO_CORRECTION,
    sample_weight=None,
    seed: int = 0,
    max_iter: int = 500,
) -> ResidualLogisticGate:
    """Fit a bounded CLIP-first gate on the final fused-probability BCE."""

    del seed  # Kept in the public signature for deterministic experiment APIs.
    feature_names = tuple(feature_names)
    gate_features = np.asarray(gate_features, dtype=np.float64)
    p_clip, p_dino = _probability_pair(p_clip, p_dino)
    labels = np.asarray(labels, dtype=np.int64)
    if gate_features.shape != (len(p_clip), len(feature_names)):
        raise ValueError("gate feature matrix shape mismatch")
    if not np.isfinite(gate_features).all():
        raise ValueError("gate features contain non-finite values")
    if labels.shape != p_clip.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must align and contain both Real and AI examples")
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError("C must be positive and finite")
    if not np.isfinite(upper) or not 0.0 < upper <= MAX_DINO_CORRECTION:
        raise ValueError("upper must be finite and in (0, 0.5]")
    if sample_weight is None:
        sample_weight = balanced_sample_weights(labels)
    else:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != labels.shape:
            raise ValueError("sample weights must align with labels")
        if not np.isfinite(sample_weight).all() or np.any(sample_weight < 0):
            raise ValueError("sample weights must be finite and non-negative")
        if float(np.sum(sample_weight)) <= 0:
            raise ValueError("sample weights must have positive total weight")

    def objective(parameters: np.ndarray) -> float:
        coef = parameters[:-1]
        intercept = parameters[-1]
        lam = clip_residual_lambda(
            gate_features @ coef + intercept,
            upper=upper,
        )
        probabilities = p_clip + lam * (p_dino - p_clip)
        bce = _weighted_bce(labels, probabilities, sample_weight)
        return bce + 0.5 * float(coef @ coef) / float(c_value)

    initial_lambda = min(0.05, 0.5 * upper)
    initial_intercept = float(np.arctanh(2.0 * initial_lambda - 1.0))
    initial = np.zeros(len(feature_names) + 1, dtype=np.float64)
    initial[-1] = initial_intercept
    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-10},
    )
    if not fitted.success:
        raise RuntimeError(f"residual gate optimization failed: {fitted.message}")
    return ResidualLogisticGate(
        fitted.x[:-1],
        fitted.x[-1],
        upper=upper,
        feature_names=feature_names,
    )


def residual_combine(p_clip, p_dino, lam) -> np.ndarray:
    """Apply a CLIP-first residual correction with bounded per-image weights."""

    p_clip, p_dino = _probability_pair(p_clip, p_dino)
    lam = np.asarray(lam, dtype=np.float64)
    if lam.shape != p_clip.shape:
        raise ValueError("lambda and probability arrays must have the same shape")
    if not np.isfinite(lam).all():
        raise ValueError("lambda values must be finite")
    if np.any((lam < 0.0) | (lam > MAX_DINO_CORRECTION)):
        raise ValueError("lambda values must be in [0, 0.5]")
    return p_clip + lam * (p_dino - p_clip)
