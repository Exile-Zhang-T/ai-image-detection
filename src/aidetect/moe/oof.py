"""Leakage-safe out-of-fold expert scores for gate training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class OOFScoreTable:
    domain: np.ndarray
    generator: np.ndarray
    split: np.ndarray
    label_ai: np.ndarray
    p_clip: np.ndarray
    p_dino: np.ndarray
    fold_id: np.ndarray
    row_index: np.ndarray
    report: dict

    def __len__(self) -> int:
        return int(self.row_index.shape[0])


def _aligned_columns(
    *,
    labels,
    groups,
    domains,
    splits,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups).astype(str, copy=False)
    domains = np.asarray(domains).astype(str, copy=False)
    splits = np.asarray(splits).astype(str, copy=False)
    arrays = {
        "labels": labels,
        "groups": groups,
        "domains": domains,
        "splits": splits,
    }
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError("labels, groups, domains and splits must be one-dimensional")
    if len({values.shape[0] for values in arrays.values()}) != 1:
        raise ValueError("labels, groups, domains and splits must have the same row count")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary with 0=Real and 1=AI")
    if np.any(groups == "") or np.any(domains == ""):
        raise ValueError("groups and domains must not contain empty values")
    unsupported = sorted(set(splits.tolist()).difference(
        {"train", "validation", "calibration", "test"}
    ))
    if unsupported:
        raise ValueError(f"unsupported split values: {unsupported}")
    return labels, groups, domains, splits


def _validate_features(features, labels: np.ndarray, name: str) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError(f"{name} features must be two-dimensional")
    if features.shape[0] != labels.shape[0]:
        raise ValueError(f"{name} feature and label row counts differ")
    if features.shape[1] == 0:
        raise ValueError(f"{name} features must contain at least one column")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} features contain non-finite values")
    return features


def assert_one_prediction_per_row(indices, expected_rows: int) -> None:
    """Require OOF predictions to cover exactly ``range(expected_rows)``."""

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError("OOF prediction indices must be one-dimensional")
    if not np.array_equal(np.sort(indices), np.arange(expected_rows)):
        raise ValueError("OOF predictions must cover every row exactly once")


def make_group_folds(
    groups,
    labels,
    *,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Return stratified folds whose groups never cross a train/validation boundary."""

    groups = np.asarray(groups).astype(str, copy=False)
    labels = np.asarray(labels, dtype=np.int64)
    if groups.ndim != 1 or labels.shape != groups.shape:
        raise ValueError("groups and labels must be aligned one-dimensional arrays")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary with 0=Real and 1=AI")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if len(np.unique(groups)) < n_splits:
        raise ValueError("n_splits cannot exceed the number of unique groups")

    group_labels: dict[str, int] = {}
    for group in np.unique(groups):
        values = set(labels[groups == group].tolist())
        if len(values) != 1:
            raise ValueError(f"group {group!r} contains multiple labels")
        group_labels[str(group)] = next(iter(values))
    if set(group_labels.values()) != {0, 1}:
        raise ValueError("groups must contain both Real and AI examples")

    folds = np.full(labels.shape, -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    for fold_id, (_, validation) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups)
    ):
        folds[validation] = fold_id

    if np.any(folds < 0):
        raise RuntimeError("group fold generation left rows unassigned")
    for fold_id in range(n_splits):
        validation = folds == fold_id
        if set(labels[validation]) != {0, 1}:
            raise ValueError(f"fold {fold_id} must contain both Real and AI examples")
    return folds


def make_stratified_folds(
    labels,
    *,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Make label-stratified folds for datasets with too few real-source groups."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both Real and AI examples")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")

    folds = np.full(labels.shape, -1, dtype=np.int64)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    for fold_id, (_, validation) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        folds[validation] = fold_id
    if np.any(folds < 0):
        raise RuntimeError("stratified fold generation left rows unassigned")
    return folds


def _fit_oof_for_features(
    features: np.ndarray,
    labels: np.ndarray,
    fold_ids: np.ndarray,
    *,
    c_value: float,
    seed: int,
) -> np.ndarray:
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError("C must be positive and finite")
    predictions = np.full(labels.shape, np.nan, dtype=np.float64)
    for fold_id in np.unique(fold_ids):
        validation = fold_ids == fold_id
        training = ~validation
        if set(labels[training]) != {0, 1}:
            raise ValueError(f"fold {fold_id} training rows must contain both classes")
        scaler = StandardScaler().fit(features[training])
        model = LogisticRegression(
            C=float(c_value),
            max_iter=4000,
            class_weight="balanced",
            random_state=seed,
        ).fit(scaler.transform(features[training]), labels[training])
        predictions[validation] = model.predict_proba(
            scaler.transform(features[validation])
        )[:, 1]
    if not np.isfinite(predictions).all():
        raise RuntimeError("OOF prediction generation left missing values")
    return predictions


def generate_oof_predictions(
    features,
    labels,
    groups,
    *,
    c_value: float,
    n_splits: int,
    seed: int,
    fold_strategy: str = "group",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one prediction per row using fixed hyperparameters."""

    labels, groups, _, _ = _aligned_columns(
        labels=labels,
        groups=groups,
        domains=np.full(np.asarray(labels).shape, "dataset"),
        splits=np.full(np.asarray(labels).shape, "train"),
    )
    features = _validate_features(features, labels, "expert")
    if fold_strategy == "group":
        fold_ids = make_group_folds(
            groups,
            labels,
            n_splits=n_splits,
            seed=seed,
        )
    elif fold_strategy == "stratified":
        fold_ids = make_stratified_folds(
            labels,
            n_splits=n_splits,
            seed=seed,
        )
    else:
        raise ValueError("fold_strategy must be 'group' or 'stratified'")
    predictions = _fit_oof_for_features(
        features,
        labels,
        fold_ids,
        c_value=c_value,
        seed=seed,
    )
    return predictions, fold_ids


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def build_oof_score_table(
    *,
    clip_features,
    dino_features,
    labels,
    groups,
    domains,
    splits,
    clip_c: float,
    dino_c: float,
    n_splits: int,
    seed: int,
    fold_strategy: str = "group",
) -> OOFScoreTable:
    """Fit temporary expert probes on non-test folds and collect aligned scores."""

    labels, groups, domains, splits = _aligned_columns(
        labels=labels,
        groups=groups,
        domains=domains,
        splits=splits,
    )
    clip_features = _validate_features(clip_features, labels, "CLIP")
    dino_features = _validate_features(dino_features, labels, "DINO")

    selected = np.flatnonzero(splits != "test").astype(np.int64)
    if selected.size == 0:
        raise ValueError("no non-test rows are available for OOF scoring")
    selected_groups = groups[selected]
    selected_labels = labels[selected]
    if fold_strategy == "group":
        fold_ids = make_group_folds(
            selected_groups,
            selected_labels,
            n_splits=n_splits,
            seed=seed,
        )
    elif fold_strategy == "stratified":
        fold_ids = make_stratified_folds(
            selected_labels,
            n_splits=n_splits,
            seed=seed,
        )
    else:
        raise ValueError("fold_strategy must be 'group' or 'stratified'")
    p_clip = _fit_oof_for_features(
        clip_features[selected],
        selected_labels,
        fold_ids,
        c_value=clip_c,
        seed=seed,
    )
    p_dino = _fit_oof_for_features(
        dino_features[selected],
        selected_labels,
        fold_ids,
        c_value=dino_c,
        seed=seed,
    )

    fold_counts = {
        f"fold_{fold_id}": int(np.sum(fold_ids == fold_id))
        for fold_id in range(n_splits)
    }
    domain_values, domain_counts = np.unique(domains[selected], return_counts=True)
    generator_values, generator_counts = np.unique(
        selected_groups, return_counts=True
    )
    report = {
        "schema_version": 1,
        "seed": int(seed),
        "fold_count": int(n_splits),
        "fold_protocol": fold_strategy,
        "selected_row_count": int(selected.size),
        "fit_row_count": int(np.sum(splits == "train")),
        "validation_row_count": int(np.sum(splits == "validation")),
        "test_row_count": int(np.sum(splits == "test")),
        "test_rows_used": False,
        "fold_counts": fold_counts,
        "domain_counts": {
            str(value): int(count)
            for value, count in zip(domain_values, domain_counts, strict=True)
        },
        "generator_counts": {
            str(value): int(count)
            for value, count in zip(generator_values, generator_counts, strict=True)
        },
        "clip_c": float(clip_c),
        "dino_c": float(dino_c),
        "oof_auroc": {
            "clip": _safe_auc(selected_labels, p_clip),
            "dino": _safe_auc(selected_labels, p_dino),
        },
    }
    return OOFScoreTable(
        domain=domains[selected].copy(),
        generator=selected_groups.copy(),
        split=splits[selected].copy(),
        label_ai=selected_labels.copy(),
        p_clip=p_clip,
        p_dino=p_dino,
        fold_id=fold_ids,
        row_index=selected,
        report=report,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_oof_outputs(
    table: OOFScoreTable,
    json_path: str | Path,
    npz_path: str | Path,
    *,
    dataset_id: str,
    feature_cache_sha256: dict[str, str],
) -> tuple[Path, Path]:
    """Persist the OOF arrays and a hash-bound JSON manifest."""

    json_path = Path(json_path)
    npz_path = Path(npz_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        domain=table.domain,
        generator=table.generator,
        split=table.split,
        label_ai=table.label_ai,
        p_clip=table.p_clip,
        p_dino=table.p_dino,
        fold_id=table.fold_id,
        row_index=table.row_index,
    )
    report = {
        **table.report,
        "dataset_id": dataset_id,
        "feature_cache_sha256": dict(sorted(feature_cache_sha256.items())),
        "oof_npz": npz_path.name,
        "oof_npz_sha256": _sha256(npz_path),
    }
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return json_path, npz_path
