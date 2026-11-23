"""Pure-numpy helpers for the frozen real/AI image-detection bundle.

Feature extraction is intentionally separate from this module. The CLI can
compute CLIP and DINO features with the frozen backbone cache/configuration,
then use these helpers to verify the bundle and produce the final score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


_REQUIRED_FIELDS = frozenset(
    {
        "clip_mean",
        "clip_scale",
        "clip_coef",
        "clip_intercept",
        "dino_mean",
        "dino_scale",
        "dino_coef",
        "dino_intercept",
        "threshold",
        "model_version",
        "label_map",
    }
)


def required_fields() -> frozenset[str]:
    """Return the fields required in a frozen inference bundle."""
    return _REQUIRED_FIELDS


def load_model_bundle(path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate a pickle-free ``.npz`` inference bundle."""
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = _REQUIRED_FIELDS.difference(archive.files)
        if missing:
            raise ValueError(
                f"missing bundle fields: {', '.join(sorted(missing))}"
            )
        bundle = {name: archive[name].copy() for name in archive.files}

    for prefix in ("clip", "dino"):
        mean = np.asarray(bundle[f"{prefix}_mean"], dtype=np.float64).reshape(-1)
        scale = np.asarray(bundle[f"{prefix}_scale"], dtype=np.float64).reshape(-1)
        coef = np.asarray(bundle[f"{prefix}_coef"], dtype=np.float64).reshape(-1)
        if not (mean.shape == scale.shape == coef.shape):
            raise ValueError(f"{prefix} scaler and probe dimensions do not match")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError(f"{prefix} scaler contains non-finite values")
        if not np.isfinite(coef).all() or np.any(scale == 0):
            raise ValueError(f"{prefix} probe or scaler is invalid")

    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    if not np.isfinite(threshold):
        raise ValueError("threshold is not finite")
    label_map = np.asarray(bundle["label_map"]).astype(str).reshape(-1)
    if label_map.tolist() != ["real", "ai"]:
        raise ValueError("label_map must be ['real', 'ai']")
    return bundle


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def _branch_probability(
    features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[None, :]
    if features.ndim != 2 or features.shape[1] != mean.size:
        raise ValueError(
            f"feature dimension mismatch: expected {mean.size}, got {features.shape}"
        )
    logits = ((features - mean) / scale) @ coef + float(
        np.asarray(intercept).reshape(())
    )
    return _sigmoid(logits)


def branch_probabilities(
    bundle: Mapping[str, np.ndarray],
    clip_features: np.ndarray,
    dino_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the CLIP and DINO AI-class probabilities separately."""
    p_clip = _branch_probability(
        clip_features,
        np.asarray(bundle["clip_mean"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["clip_scale"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["clip_coef"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["clip_intercept"]).reshape(()),
    )
    p_dino = _branch_probability(
        dino_features,
        np.asarray(bundle["dino_mean"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["dino_scale"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["dino_coef"], dtype=np.float64).reshape(-1),
        np.asarray(bundle["dino_intercept"]).reshape(()),
    )
    if p_clip.shape != p_dino.shape:
        raise ValueError("CLIP and DINO feature batch sizes do not match")
    return p_clip, p_dino


def late_fusion_score(
    bundle: Mapping[str, np.ndarray],
    clip_features: np.ndarray,
    dino_features: np.ndarray,
) -> np.ndarray:
    """Return the 50:50 average of the two frozen branch probabilities."""
    p_clip, p_dino = branch_probabilities(
        bundle,
        clip_features=clip_features,
        dino_features=dino_features,
    )
    return 0.5 * (p_clip + p_dino)


def prediction_from_score(bundle: Mapping[str, np.ndarray], score: float) -> str:
    """Apply the frozen threshold using a strict greater-than decision."""
    score = float(score)
    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    if not np.isfinite(score):
        raise ValueError("score is not finite")
    labels = np.asarray(bundle["label_map"]).astype(str).reshape(-1)
    return str(labels[1] if score > threshold else labels[0])
