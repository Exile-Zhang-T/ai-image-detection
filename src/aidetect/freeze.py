"""Fit and persist the frozen CLIP + DINO mean-token late-fusion detector."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from .inference import late_fusion_score


def stratified_group_condition_split(
    groups: np.ndarray,
    conditions: np.ndarray,
    *,
    seed: int = 0,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split each group x condition cell without overlap."""
    groups = np.asarray(groups).astype(str)
    conditions = np.asarray(conditions).astype(str)
    if groups.shape != conditions.shape or groups.ndim != 1:
        raise ValueError("groups and conditions must be equal-length 1-D arrays")
    if len(groups) < 3:
        raise ValueError("at least three samples are required")
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1):
        raise ValueError("split fractions must be between zero and one")
    if val_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must sum below one")

    rng = np.random.RandomState(seed)
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for group in sorted(set(groups)):
        for condition in sorted(set(conditions)):
            indices = np.flatnonzero(
                (groups == group) & (conditions == condition)
            )
            rng.shuffle(indices)
            n = len(indices)
            if n == 0:
                continue
            if n < 3:
                train.extend(indices.tolist())
                continue
            n_test = max(1, int(round(test_fraction * n)))
            n_val = max(1, int(round(val_fraction * n)))
            while n_test + n_val >= n:
                if n_test >= n_val and n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
            test.extend(indices[:n_test].tolist())
            val.extend(indices[n_test:n_test + n_val].tolist())
            train.extend(indices[n_test + n_val:].tolist())
    return (
        np.asarray(sorted(train), dtype=np.int64),
        np.asarray(sorted(val), dtype=np.int64),
        np.asarray(sorted(test), dtype=np.int64),
    )


def _probe_probability(payload: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    mean = np.asarray(payload["mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(payload["scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(payload["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(payload["intercept"]).reshape(()))
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[None, :]
    logits = ((features - mean) / scale) @ coef + intercept
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def fit_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    *,
    random_state: int = 0,
    c_grid: Iterable[float] = (0.001, 0.01, 0.1, 1.0),
) -> tuple[dict[str, np.ndarray | float], float]:
    """Fit a standardised L2 logistic probe and select its regularisation on val."""
    train_features = np.asarray(train_features, dtype=np.float64)
    val_features = np.asarray(val_features, dtype=np.float64)
    train_labels = np.asarray(train_labels, dtype=np.int64).reshape(-1)
    val_labels = np.asarray(val_labels, dtype=np.int64).reshape(-1)
    if train_features.ndim != 2 or val_features.ndim != 2:
        raise ValueError("features must be two-dimensional")
    if train_features.shape[1] != val_features.shape[1]:
        raise ValueError("train and validation feature dimensions differ")
    if len(train_features) != len(train_labels) or len(val_features) != len(val_labels):
        raise ValueError("feature and label row counts differ")
    if set(np.unique(train_labels)) != {0, 1}:
        raise ValueError("training labels must contain both 0 and 1")

    scaler = StandardScaler().fit(train_features)
    train_scaled = scaler.transform(train_features)
    val_scaled = scaler.transform(val_features)
    best = None
    for c in c_grid:
        clf = LogisticRegression(
            C=float(c),
            max_iter=4000,
            class_weight="balanced",
            random_state=random_state,
        ).fit(train_scaled, train_labels)
        auc = float(
            roc_auc_score(
                val_labels,
                clf.predict_proba(val_scaled)[:, 1],
            )
        )
        if best is None or auc > best[0]:
            best = (auc, float(c), clf)
    assert best is not None
    auc, selected_c, clf = best
    payload = {
        "mean": scaler.mean_.astype(np.float64),
        "scale": scaler.scale_.astype(np.float64),
        "coef": clf.coef_[0].astype(np.float64),
        "intercept": np.asarray(clf.intercept_[0], dtype=np.float64),
        "selected_c": np.asarray(selected_c, dtype=np.float64),
    }
    return payload, auc


def train_late_fusion(
    clip_train: np.ndarray,
    dino_train: np.ndarray,
    y_train: np.ndarray,
    clip_val: np.ndarray,
    dino_val: np.ndarray,
    y_val: np.ndarray,
    *,
    model_version: str,
    threshold_quantile: float = 0.99,
    random_state: int = 0,
) -> dict[str, np.ndarray]:
    """Fit both branches and freeze their 50:50 late-fusion threshold."""
    if not 0.5 <= threshold_quantile < 1:
        raise ValueError("threshold_quantile must be in [0.5, 1)")
    y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)
    y_val = np.asarray(y_val, dtype=np.int64).reshape(-1)
    clip_payload, clip_val_auc = fit_probe(
        clip_train, y_train, clip_val, y_val, random_state=random_state
    )
    dino_payload, dino_val_auc = fit_probe(
        dino_train, y_train, dino_val, y_val, random_state=random_state
    )
    bundle: dict[str, np.ndarray] = {
        "clip_mean": clip_payload["mean"],
        "clip_scale": clip_payload["scale"],
        "clip_coef": clip_payload["coef"],
        "clip_intercept": np.asarray(clip_payload["intercept"]),
        "dino_mean": dino_payload["mean"],
        "dino_scale": dino_payload["scale"],
        "dino_coef": dino_payload["coef"],
        "dino_intercept": np.asarray(dino_payload["intercept"]),
        "threshold": np.asarray(0.0, dtype=np.float64),
        "model_version": np.asarray(model_version),
        "label_map": np.asarray(["real", "ai"]),
        "clip_selected_c": np.asarray(clip_payload["selected_c"]),
        "dino_selected_c": np.asarray(dino_payload["selected_c"]),
        "clip_validation_auroc": np.asarray(clip_val_auc, dtype=np.float64),
        "dino_validation_auroc": np.asarray(dino_val_auc, dtype=np.float64),
    }
    val_scores = late_fusion_score(bundle, clip_val, dino_val)
    real_scores = val_scores[y_val == 0]
    if real_scores.size == 0:
        raise ValueError("validation split contains no real examples")
    bundle["threshold"] = np.asarray(
        np.quantile(real_scores, threshold_quantile), dtype=np.float64
    )
    bundle["fusion_validation_auroc"] = np.asarray(
        roc_auc_score(y_val, val_scores), dtype=np.float64
    )
    return bundle


def save_bundle(path: str | Path, bundle: dict[str, np.ndarray]) -> None:
    """Persist a frozen bundle without pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **bundle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_bundle_from_caches(
    clip_cache: str | Path,
    dino_cache: str | Path,
    bundle_path: str | Path,
    report_path: str | Path,
    *,
    model_version: str,
    feature_cache_dataset_id: str | None = None,
    random_state: int = 0,
    threshold_quantile: float = 0.99,
) -> dict:
    """Train the frozen detector from aligned CLIP and DINO feature caches."""
    clip_cache = Path(clip_cache)
    dino_cache = Path(dino_cache)
    with np.load(clip_cache, allow_pickle=False) as clip_zip:
        clip = np.asarray(clip_zip["l10"], dtype=np.float64)
        clip_y = np.asarray(clip_zip["y"], dtype=np.int64)
        groups = np.asarray(clip_zip["group"]).astype(str)
        conditions = np.asarray(clip_zip["condition"]).astype(str)
    with np.load(dino_cache, allow_pickle=False) as dino_zip:
        dino = np.asarray(dino_zip["mean_tokens"], dtype=np.float64)
        index = np.asarray(dino_zip["index"], dtype=np.int64)
        dino_y = np.asarray(dino_zip["y"], dtype=np.int64)
        dino_groups = np.asarray(dino_zip["group"]).astype(str)
        dino_conditions = np.asarray(dino_zip["condition"]).astype(str)

    if index.ndim != 1 or np.any(index < 0) or np.any(index >= len(clip)):
        raise ValueError("DINO cache index is outside the CLIP cache")
    if len(index) != len(clip) or len(np.unique(index)) != len(clip):
        raise ValueError("DINO cache must cover each CLIP row exactly once")
    if not np.array_equal(clip_y[index], dino_y):
        raise ValueError("clip and dino labels do not align")
    if not np.array_equal(groups[index], dino_groups):
        raise ValueError("clip and dino groups do not align")
    if not np.array_equal(conditions[index], dino_conditions):
        raise ValueError("clip and dino conditions do not align")

    # The corrected DINO cache can be stored in a different row order. Reorder
    # it to CLIP's canonical index before positional training.
    identity_index = bool(np.array_equal(index, np.arange(len(clip))))
    order = np.argsort(index)
    dino = dino[order]
    dino_y = dino_y[order]

    # Cached WildFake labels use 0=fake and 1=real. The frozen model uses
    # 0=real and 1=AI, so invert the label before fitting.
    ai_labels = (dino_y == 0).astype(np.int64)

    train, val, test = stratified_group_condition_split(
        groups,
        conditions,
        seed=random_state,
        val_fraction=0.15,
        test_fraction=0.15,
    )
    bundle = train_late_fusion(
        clip[train],
        dino[train],
        ai_labels[train],
        clip[val],
        dino[val],
        ai_labels[val],
        model_version=model_version,
        threshold_quantile=threshold_quantile,
        random_state=random_state,
    )
    save_bundle(bundle_path, bundle)

    test_scores = late_fusion_score(bundle, clip[test], dino[test])
    test_labels = ai_labels[test]
    test_groups = groups[test]
    fpr, tpr, _ = roc_curve(test_labels, test_scores)
    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    real_mask = test_labels == 0
    per_generator = {}
    for group in sorted(set(test_groups[~real_mask])):
        mask = ((test_groups == group) & ~real_mask) | real_mask
        if len(np.unique(test_labels[mask])) > 1:
            per_generator[group] = float(
                roc_auc_score(test_labels[mask], test_scores[mask])
            )

    report = {
        "model_version": model_version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label_mapping": {"0": "real", "1": "ai"},
        "preprocessing": {
            "clip": {
                "model_id": "openai/clip-vit-base-patch32",
                "feature": "hidden_states[10][:, 0]",
                "dimension": int(clip.shape[1]),
                "input": "RGB resize 128x128 Lanczos, JPEG quality 90",
            },
            "dino": {
                "model_id": "facebook/dinov2-small",
                "feature": "mean(last_hidden_state[:, 1:], axis=1)",
                "dimension": int(dino.shape[1]),
                "input": "native RGB through AutoImageProcessor",
            },
            "fusion": "mean of two balanced L2 logistic positive-class probabilities",
            "threshold": {
                "rule": f"quantile({threshold_quantile}, validation real scores)",
                "value": threshold,
                "decision": "score > threshold",
            },
        },
        "data": {
            "clip_cache": clip_cache.name,
            "clip_cache_sha256": _sha256(clip_cache),
            "dino_cache": dino_cache.name,
            "dino_cache_sha256": _sha256(dino_cache),
            "dino_cache_rows": int(len(index)),
            "dino_index_identity": identity_index,
            "feature_cache_dataset_id": feature_cache_dataset_id,
            "rows": int(len(index)),
            "fake": int(np.sum(ai_labels == 1)),
            "real": int(np.sum(ai_labels == 0)),
            "protocol": "group x condition stratified 70/15/15",
            "random_state": random_state,
            "split": {
                "train": len(train),
                "validation": len(val),
                "test": len(test),
            },
        },
        "model": {
            "clip_selected_c": float(np.asarray(bundle["clip_selected_c"])),
            "dino_selected_c": float(np.asarray(bundle["dino_selected_c"])),
            "clip_validation_auroc": float(
                np.asarray(bundle["clip_validation_auroc"])
            ),
            "dino_validation_auroc": float(
                np.asarray(bundle["dino_validation_auroc"])
            ),
            "fusion_validation_auroc": float(
                np.asarray(bundle["fusion_validation_auroc"])
            ),
            "bundle_sha256": _sha256(Path(bundle_path)),
        },
        "test": {
            "auroc": float(roc_auc_score(test_labels, test_scores)),
            "tpr_at_fpr_1pct": float(np.interp(0.01, fpr, tpr)),
            "threshold_fpr": float(np.mean(test_scores[real_mask] > threshold)),
            "threshold_tpr": float(np.mean(test_scores[~real_mask] > threshold)),
            "per_generator": per_generator,
        },
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
