import json
import sys
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.oof import (
    assert_one_prediction_per_row,
    build_oof_score_table,
    generate_oof_predictions,
    make_group_folds,
    make_stratified_folds,
    write_oof_outputs,
)


def synthetic_features(n_rows=240):
    rng = np.random.RandomState(7)
    labels = np.repeat([0, 1], n_rows // 2)
    groups = np.asarray(
        [
            f"real_{(i // 2) % 4}" if label == 0 else f"fake_{i % 4}"
            for i, label in enumerate(labels)
        ]
    )
    clip = rng.normal(size=(n_rows, 8))
    dino = rng.normal(size=(n_rows, 6))
    clip[:, 0] += labels * 2.5
    dino[:, 0] += labels * 1.2
    return clip, dino, labels, groups


def test_oof_requires_one_prediction_per_row():
    indices = np.array([0, 1, 2, 2])
    with pytest.raises(ValueError, match="exactly once"):
        assert_one_prediction_per_row(indices, expected_rows=3)


def test_group_folds_keep_groups_isolated_and_both_classes():
    clip, _, labels, groups = synthetic_features()
    fold_ids = make_group_folds(groups, labels, n_splits=4, seed=3)

    assert fold_ids.shape == labels.shape
    assert set(np.unique(fold_ids)) == {0, 1, 2, 3}
    for fold_id in np.unique(fold_ids):
        validation = fold_ids == fold_id
        training = ~validation
        assert set(labels[validation]) == {0, 1}
        assert set(groups[validation]).isdisjoint(groups[training])


def test_stratified_folds_keep_both_classes_in_every_fold():
    labels = np.repeat([0, 1], 40)
    fold_ids = make_stratified_folds(labels, n_splits=5, seed=2)
    for fold_id in np.unique(fold_ids):
        assert set(labels[fold_ids == fold_id]) == {0, 1}


def test_oof_predictions_are_aligned_deterministic_and_bounded():
    clip, _, labels, groups = synthetic_features()
    first, first_folds = generate_oof_predictions(
        clip,
        labels,
        groups,
        c_value=0.1,
        n_splits=4,
        seed=11,
    )
    second, second_folds = generate_oof_predictions(
        clip,
        labels,
        groups,
        c_value=0.1,
        n_splits=4,
        seed=11,
    )

    np.testing.assert_array_equal(first_folds, second_folds)
    np.testing.assert_allclose(first, second, rtol=0, atol=0)
    assert first.shape == labels.shape
    assert np.isfinite(first).all()
    assert np.all((first >= 0.0) & (first <= 1.0))


def test_oof_score_table_never_includes_test_rows():
    clip, dino, labels, groups = synthetic_features()
    splits = np.full(labels.shape, "train", dtype="<U10")
    splits[::11] = "validation"
    splits[::7] = "test"
    domains = np.full(labels.shape, "wildfake")

    result = build_oof_score_table(
        clip_features=clip,
        dino_features=dino,
        labels=labels,
        groups=groups,
        domains=domains,
        splits=splits,
        clip_c=0.1,
        dino_c=0.1,
        n_splits=4,
        seed=5,
    )

    selected = np.flatnonzero(splits != "test")
    assert len(result.p_clip) == len(selected)
    np.testing.assert_array_equal(result.row_index, selected)
    assert set(result.split) == {"train", "validation"}
    assert result.report["test_rows_used"] is False
    assert result.report["fold_count"] == 4
    assert result.report["selected_row_count"] == len(selected)


def test_write_oof_outputs_records_hashes_and_counts(tmp_path):
    clip, dino, labels, groups = synthetic_features()
    splits = np.full(labels.shape, "train", dtype="<U10")
    splits[::11] = "validation"
    splits[::7] = "test"
    domains = np.full(labels.shape, "wildfake")
    result = build_oof_score_table(
        clip_features=clip,
        dino_features=dino,
        labels=labels,
        groups=groups,
        domains=domains,
        splits=splits,
        clip_c=0.1,
        dino_c=0.1,
        n_splits=4,
        seed=5,
    )

    json_path, npz_path = write_oof_outputs(
        result,
        tmp_path / "oof.json",
        tmp_path / "oof.npz",
        dataset_id="wildfake-test",
        feature_cache_sha256={
            "clip": "a" * 64,
            "dino": "b" * 64,
        },
    )

    report = json.loads(json_path.read_text())
    assert report["dataset_id"] == "wildfake-test"
    assert report["feature_cache_sha256"]["clip"] == "a" * 64
    assert report["fold_count"] == 4
    assert report["test_rows_used"] is False
    assert report["domain_counts"] == {"wildfake": result.report["selected_row_count"]}
    assert report["generator_counts"] == result.report["generator_counts"]

    with np.load(npz_path, allow_pickle=False) as archive:
        assert archive["p_clip"].shape == result.p_clip.shape
        assert archive["p_dino"].shape == result.p_dino.shape
        assert archive["row_index"].shape == result.row_index.shape
