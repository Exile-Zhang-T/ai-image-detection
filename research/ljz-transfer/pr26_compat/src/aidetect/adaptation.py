"""Few-shot target-domain adaptation for the routed detector.

A new deployment domain rarely has a calibrated operating point. This module
implements the minimal, auditable workflow:

1. receive a small labelled target sample (real / AI);
2. select the candidate branch with the best target AUROC;
3. fit a two-parameter Platt calibration on the target sample;
4. set the decision threshold at the requested target FPR;
5. persist a ``TargetProfile`` that the serving path can apply when the caller
   declares the target domain.

It does not fit or alter the backbones, and it refuses to build a profile when
the target sample has only one class.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def _logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(values / (1 - values))


def _validate_scores(scores: Mapping[str, np.ndarray], labels: np.ndarray) -> None:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.size == 0 or set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("target labels must contain both real (0) and AI (1)")
    for name, values in scores.items():
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size != labels.size:
            raise ValueError(f"branch {name!r} has {values.size} scores, expected {labels.size}")
        if not np.isfinite(values).all():
            raise ValueError(f"branch {name!r} contains non-finite scores")


def fit_platt(raw_scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit ``sigmoid(a * logit(score) + b)`` on labelled target scores.

    The slope must stay positive so the branch ranking is preserved. A
    one-feature logistic regression with effectively no regularisation is the
    standard Platt fit.
    """
    raw_scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if raw_scores.size != labels.size:
        raise ValueError("scores and labels must have the same length")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Platt fitting requires both classes")
    features = _logit(raw_scores).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=4000).fit(features, labels)
    slope = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope <= 0:
        raise ValueError("Platt fit produced a non-positive or non-finite slope")
    return slope, intercept


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities >= lower) & (
            probabilities < upper if index < bins - 1 else probabilities <= upper
        )
        if not np.any(mask):
            continue
        total += float(mask.mean()) * abs(
            float(labels[mask].mean()) - float(probabilities[mask].mean())
        )
    return total


@dataclass(frozen=True)
class TargetProfile:
    """A target-domain branch/calibration/threshold selection."""

    domain: str
    branch: str
    platt_slope: float
    platt_intercept: float
    threshold_raw: float
    threshold_calibrated: float
    target_fpr: float
    adaptation_auroc: float
    n_real: int
    n_fake: int
    candidate_aurocs: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": 2,
            "domain": self.domain,
            "branch": self.branch,
            "calibration": "platt",
            "platt_slope": self.platt_slope,
            "platt_intercept": self.platt_intercept,
            "threshold_raw": self.threshold_raw,
            "threshold_calibrated": self.threshold_calibrated,
            "target_fpr": self.target_fpr,
            "adaptation_auroc": self.adaptation_auroc,
            "n_real": self.n_real,
            "n_fake": self.n_fake,
            "candidate_aurocs": self.candidate_aurocs,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "TargetProfile":
        required = {
            "domain",
            "branch",
            "platt_slope",
            "platt_intercept",
            "threshold_raw",
            "threshold_calibrated",
            "target_fpr",
            "adaptation_auroc",
            "n_real",
            "n_fake",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"target profile missing fields: {sorted(missing)}")
        slope = float(payload["platt_slope"])
        intercept = float(payload["platt_intercept"])
        if not np.isfinite(slope) or slope <= 0 or not np.isfinite(intercept):
            raise ValueError("target profile Platt parameters are invalid")
        target_fpr = float(payload["target_fpr"])
        if not 0 < target_fpr < 1:
            raise ValueError("target profile target_fpr must be in (0, 1)")
        return cls(
            domain=str(payload["domain"]),
            branch=str(payload["branch"]),
            platt_slope=slope,
            platt_intercept=intercept,
            threshold_raw=float(payload["threshold_raw"]),
            threshold_calibrated=float(payload["threshold_calibrated"]),
            target_fpr=target_fpr,
            adaptation_auroc=float(payload["adaptation_auroc"]),
            n_real=int(payload["n_real"]),
            n_fake=int(payload["n_fake"]),
            candidate_aurocs={
                str(name): float(value)
                for name, value in (payload.get("candidate_aurocs") or {}).items()
            },
        )

    def calibrated_probability(self, raw_score: float) -> float:
        logit = float(_logit(np.asarray(float(raw_score))))
        return float(_sigmoid(np.asarray(self.platt_slope * logit + self.platt_intercept)))

    def decision(self, raw_score: float) -> str:
        if not np.isfinite(raw_score):
            raise ValueError("raw_score must be finite")
        return "ai" if float(raw_score) > self.threshold_raw else "real"

    def apply(self, raw_score: float) -> dict:
        return {
            "branch": self.branch,
            "model_score": float(raw_score),
            "calibrated_probability": self.calibrated_probability(raw_score),
            "threshold": self.threshold_raw,
            "calibrated_threshold": self.threshold_calibrated,
            "decision": self.decision(raw_score),
            "target_profile": self.domain,
        }


def fit_target_profile(
    domain: str,
    branch_scores: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    target_fpr: float = 0.01,
) -> TargetProfile:
    """Select the best branch on a target sample and calibrate it with Platt."""
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be in (0, 1)")
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    _validate_scores(branch_scores, labels)
    candidate_aurocs = {
        name: float(roc_auc_score(labels, np.asarray(values, dtype=np.float64)))
        for name, values in branch_scores.items()
    }
    branch = max(candidate_aurocs, key=candidate_aurocs.get)
    raw_scores = np.asarray(branch_scores[branch], dtype=np.float64).reshape(-1)
    slope, intercept = fit_platt(raw_scores, labels)
    real_scores = raw_scores[labels == 0]
    threshold_raw = float(np.quantile(real_scores, 1.0 - target_fpr))
    profile = TargetProfile(
        domain=str(domain),
        branch=branch,
        platt_slope=slope,
        platt_intercept=intercept,
        threshold_raw=threshold_raw,
        threshold_calibrated=0.0,
        target_fpr=float(target_fpr),
        adaptation_auroc=float(candidate_aurocs[branch]),
        n_real=int(np.sum(labels == 0)),
        n_fake=int(np.sum(labels == 1)),
        candidate_aurocs=candidate_aurocs,
    )
    return replace(
        profile,
        threshold_calibrated=profile.calibrated_probability(threshold_raw),
    )


def evaluate_profile(
    profile: TargetProfile,
    raw_scores: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Evaluate a target profile on held-out target rows."""
    raw_scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if raw_scores.size != labels.size:
        raise ValueError("scores and labels must have the same length")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("evaluation labels must contain both classes")
    probabilities = np.asarray(
        [profile.calibrated_probability(score) for score in raw_scores]
    )
    predicted_ai = raw_scores > profile.threshold_raw
    y_ai = labels == 1
    tp = int(np.sum(predicted_ai & y_ai))
    fp = int(np.sum(predicted_ai & ~y_ai))
    tn = int(np.sum(~predicted_ai & ~y_ai))
    fn = int(np.sum(~predicted_ai & y_ai))
    return {
        "n": int(labels.size),
        "auroc": float(roc_auc_score(labels, raw_scores)),
        "tpr_at_adapted_threshold": float(tp / (tp + fn)) if tp + fn else None,
        "fpr_at_adapted_threshold": float(fp / (fp + tn)) if fp + tn else None,
        "tpr_at_1pct_fpr_oracle": tpr_at_fpr(labels, raw_scores, 0.01),
        "ece_calibrated": float(expected_calibration_error(labels, probabilities)),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def save_profile(path: str | Path, profile: TargetProfile) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_profile(path: str | Path) -> TargetProfile:
    return TargetProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TargetSelector:
    """Three-class registered-domain selector (legacy / modern / target).

    The selector is trained on labelled domain blocks and outputs a target-class
    probability. It is a *registered-domain* selector, not open-set OOD.
    """

    classes: tuple[str, ...]
    target_class: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    selector_version: str = "target-selector-v1"
    high_threshold: float = 0.9
    low_threshold: float = 0.5

    def __post_init__(self):
        if self.target_class not in self.classes:
            raise ValueError("target_class must be one of classes")
        if not 0 < self.low_threshold < self.high_threshold < 1:
            raise ValueError("selector thresholds must satisfy 0 < low < high < 1")
        if not isinstance(self.selector_version, str) or not self.selector_version:
            raise ValueError("selector_version must be a non-empty string")
        mean = np.asarray(self.mean, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        coef = np.asarray(self.coef, dtype=np.float64)
        intercept = np.asarray(self.intercept, dtype=np.float64)
        if mean.ndim != 1 or mean.shape != scale.shape:
            raise ValueError("selector mean/scale must be equal-length vectors")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("selector mean/scale must be finite")
        if np.any(scale <= 0):
            raise ValueError("selector scale must be strictly positive")
        if coef.ndim != 2 or coef.shape[0] != len(self.classes) or coef.shape[1] != mean.size:
            raise ValueError("selector coefficient shape does not match classes/features")
        if intercept.shape != (len(self.classes),):
            raise ValueError("selector intercept dimension mismatch")
        if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
            raise ValueError("selector coefficients must be finite")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "coef", coef)
        object.__setattr__(self, "intercept", intercept)

    @property
    def target_index(self) -> int:
        return self.classes.index(self.target_class)

    def probabilities(self, clip_features: np.ndarray) -> np.ndarray:
        features = np.asarray(clip_features, dtype=np.float64)
        if features.ndim == 1:
            features = features[None, :]
        if features.shape[1] != self.mean.size:
            raise ValueError(
                f"selector feature dimension mismatch: expected {self.mean.size}, got {features.shape}"
            )
        logits = ((features - self.mean) / self.scale) @ self.coef.T + self.intercept
        logits = np.clip(logits, -60.0, 60.0)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def target_probability(self, clip_features: np.ndarray) -> float:
        return float(self.probabilities(clip_features)[0, self.target_index])

    def choose(self, clip_features: np.ndarray) -> str:
        probability = self.target_probability(clip_features)
        if probability >= self.high_threshold:
            return "target"
        if probability >= self.low_threshold:
            return "uncertain"
        return "other"

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "selector_version": self.selector_version,
            "classes": list(self.classes),
            "target_class": self.target_class,
            "high_threshold": self.high_threshold,
            "low_threshold": self.low_threshold,
            "feature_dim": int(self.mean.size),
            "n_classes": len(self.classes),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            classes=np.asarray(self.classes),
            target_class=np.asarray(self.target_class),
            selector_version=np.asarray(self.selector_version),
            mean=self.mean,
            scale=self.scale,
            coef=self.coef,
            intercept=self.intercept,
            high_threshold=np.asarray(self.high_threshold, dtype=np.float64),
            low_threshold=np.asarray(self.low_threshold, dtype=np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TargetSelector":
        with np.load(Path(path), allow_pickle=False) as archive:
            missing = {
                "classes",
                "target_class",
                "mean",
                "scale",
                "coef",
                "intercept",
                "high_threshold",
                "low_threshold",
            }.difference(archive.files)
            if missing:
                raise ValueError(f"selector artifact missing fields: {sorted(missing)}")
            return cls(
                classes=tuple(np.asarray(archive["classes"]).astype(str)),
                target_class=str(np.asarray(archive["target_class"]).reshape(())),
                selector_version=(
                    str(np.asarray(archive["selector_version"]).reshape(()))
                    if "selector_version" in archive.files
                    else "target-selector-v1"
                ),
                mean=np.asarray(archive["mean"], dtype=np.float64),
                scale=np.asarray(archive["scale"], dtype=np.float64),
                coef=np.asarray(archive["coef"], dtype=np.float64),
                intercept=np.asarray(archive["intercept"], dtype=np.float64),
                high_threshold=float(np.asarray(archive["high_threshold"]).reshape(())),
                low_threshold=float(np.asarray(archive["low_threshold"]).reshape(())),
            )


def fit_target_selector(
    feature_blocks: Mapping[str, np.ndarray],
    *,
    target_class: str = "target",
    c_value: float = 0.01,
    high_threshold: float = 0.9,
    low_threshold: float = 0.5,
    selector_version: str = "target-selector-v1",
    random_state: int = 0,
) -> TargetSelector:
    """Fit a multinomial registered-domain selector on labelled blocks."""
    from sklearn.preprocessing import StandardScaler

    if target_class not in feature_blocks:
        raise ValueError("feature_blocks must contain the target_class block")
    if len(feature_blocks) < 2:
        raise ValueError("at least two domain blocks are required")
    classes = tuple(sorted(feature_blocks))
    blocks = [np.asarray(feature_blocks[name], dtype=np.float64) for name in classes]
    if any(block.ndim != 2 for block in blocks):
        raise ValueError("feature blocks must be two-dimensional")
    if len({block.shape[1] for block in blocks}) != 1:
        raise ValueError("feature blocks must share the same dimension")
    features = np.concatenate(blocks, axis=0)
    labels = np.concatenate(
        [np.full(len(block), index, dtype=np.int64) for index, block in enumerate(blocks)]
    )
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(
        C=float(c_value),
        max_iter=4000,
        class_weight="balanced",
        random_state=random_state,
    ).fit(scaler.transform(features), labels)
    return TargetSelector(
        classes=classes,
        target_class=target_class,
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
        coef=np.asarray(model.coef_, dtype=np.float64),
        intercept=np.asarray(model.intercept_, dtype=np.float64),
        selector_version=selector_version,
        high_threshold=float(high_threshold),
        low_threshold=float(low_threshold),
    )

