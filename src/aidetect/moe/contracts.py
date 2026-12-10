"""Typed score tables and leakage checks for gate fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SUPPORTED_SPLITS = frozenset({"train", "validation", "calibration", "test"})


def _one_dimensional(name: str, values) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def _string_column(name: str, values) -> np.ndarray:
    array = np.asarray(values).astype(str, copy=False)
    if np.any(array == ""):
        raise ValueError(f"{name} must not contain empty values")
    return array


def _probability_column(name: str, values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{name} must be between 0 and 1")
    return array


@dataclass(frozen=True)
class ExpertScoreTable:
    """Aligned expert scores and evaluation metadata for one dataset."""

    domain: np.ndarray
    generator: np.ndarray
    split: np.ndarray
    label_ai: np.ndarray
    p_clip: np.ndarray
    p_dino: np.ndarray

    def __post_init__(self) -> None:
        domain = _string_column("domain", self.domain)
        generator = _string_column("generator", self.generator)
        split = _string_column("split", self.split)
        label_ai = _one_dimensional("label_ai", self.label_ai).astype(
            np.int64, copy=False
        )
        p_clip = _one_dimensional(
            "p_clip", _probability_column("p_clip", self.p_clip)
        )
        p_dino = _one_dimensional(
            "p_dino", _probability_column("p_dino", self.p_dino)
        )

        columns = {
            "domain": domain,
            "generator": generator,
            "split": split,
            "label_ai": label_ai,
            "p_clip": p_clip,
            "p_dino": p_dino,
        }
        row_counts = {name: values.shape[0] for name, values in columns.items()}
        if len(set(row_counts.values())) != 1:
            raise ValueError("all score-table columns must have the same row count")
        if not np.isin(label_ai, [0, 1]).all():
            raise ValueError("labels must be binary with 0=Real and 1=AI")

        unsupported = sorted(set(split.tolist()).difference(SUPPORTED_SPLITS))
        if unsupported:
            raise ValueError(f"unsupported split values: {unsupported}")

        for name, values in columns.items():
            object.__setattr__(self, name, values)

    def __len__(self) -> int:
        return int(self.split.shape[0])


def validate_no_test_leakage(
    table: ExpertScoreTable,
    fit_mask: np.ndarray,
) -> None:
    """Raise when any row selected for fitting belongs to the test split."""

    row_count = len(table)
    mask = np.asarray(fit_mask)

    if mask.dtype == np.bool_:
        if mask.shape != (row_count,):
            raise ValueError("boolean fit_mask must have shape (N,)")
        selected = table.split[mask]
    elif np.issubdtype(mask.dtype, np.integer):
        indices = np.asarray(mask, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("integer fit_mask must be one-dimensional")
        if np.any(indices < 0) or np.any(indices >= row_count):
            raise ValueError("fit_mask row index is out of bounds")
        if np.unique(indices).size != indices.size:
            raise ValueError("fit_mask row indices must be unique")
        selected = table.split[indices]
    else:
        raise TypeError("fit_mask must contain booleans or integer row indices")

    if np.any(selected == "test"):
        raise ValueError("gate fit mask includes test rows")
