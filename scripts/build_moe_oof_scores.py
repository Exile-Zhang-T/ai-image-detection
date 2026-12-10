"""Build leakage-safe CLIP and DINO OOF scores from aligned feature caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.moe.oof import build_oof_score_table, write_oof_outputs  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_wildfake_like(
    *,
    clip_path: Path,
    dino_path: Path,
    clip_key: str,
    dino_key: str,
    dino_index_key: str,
    label_key: str,
    group_key: str,
    condition_key: str,
    invert_labels: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(clip_path, allow_pickle=False) as clip_zip:
        clip = np.asarray(clip_zip[clip_key], dtype=np.float32)
        raw_labels = np.asarray(clip_zip[label_key], dtype=np.int64)
        groups = np.asarray(clip_zip[group_key]).astype(str)
        conditions = np.asarray(clip_zip[condition_key]).astype(str)
    with np.load(dino_path, allow_pickle=False) as dino_zip:
        dino = np.asarray(dino_zip[dino_key], dtype=np.float32)
        index = np.asarray(dino_zip[dino_index_key], dtype=np.int64)
        dino_labels = np.asarray(dino_zip[label_key], dtype=np.int64)
        dino_groups = np.asarray(dino_zip[group_key]).astype(str)
        dino_conditions = np.asarray(dino_zip[condition_key]).astype(str)

    if index.ndim != 1 or np.any(index < 0) or np.any(index >= len(clip)):
        raise ValueError("DINO index is outside the CLIP cache")
    if len(index) != len(clip) or len(np.unique(index)) != len(clip):
        raise ValueError("DINO cache must cover each CLIP row exactly once")
    order = np.argsort(index)
    if not np.array_equal(raw_labels[index], dino_labels):
        raise ValueError("CLIP and DINO labels do not align")
    if not np.array_equal(groups[index], dino_groups):
        raise ValueError("CLIP and DINO groups do not align")
    if not np.array_equal(conditions[index], dino_conditions):
        raise ValueError("CLIP and DINO conditions do not align")
    dino = dino[order]
    labels = raw_labels
    if invert_labels:
        labels = 1 - labels
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    return clip, dino, labels, groups, conditions


def _load_openfake(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "core_train_l10",
            "core_train_dino",
            "core_train_y",
            "core_train_model",
            "core_validation_l10",
            "core_validation_dino",
            "core_validation_y",
            "core_validation_model",
            "core_test_l10",
            "core_test_y",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"missing OpenFake fields: {sorted(missing)}")
        clip = np.concatenate(
            [
                np.asarray(archive["core_train_l10"], dtype=np.float32),
                np.asarray(archive["core_validation_l10"], dtype=np.float32),
            ]
        )
        dino = np.concatenate(
            [
                np.asarray(archive["core_train_dino"], dtype=np.float32),
                np.asarray(archive["core_validation_dino"], dtype=np.float32),
            ]
        )
        raw_labels = np.concatenate(
            [
                np.asarray(archive["core_train_y"], dtype=np.int64),
                np.asarray(archive["core_validation_y"], dtype=np.int64),
            ]
        )
        groups = np.concatenate(
            [
                np.asarray(archive["core_train_model"]).astype(str),
                np.asarray(archive["core_validation_model"]).astype(str),
            ]
        )
    labels = 1 - raw_labels
    conditions = np.asarray(
        ["core_train"] * 1250 + ["core_validation"] * 1250
    )
    if len(clip) != 2500 or labels.shape != groups.shape:
        raise ValueError("OpenFake core_train/core_validation shapes are inconsistent")
    return clip, dino, labels, groups, conditions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--format",
        choices=("wildfake", "openfake"),
        default="wildfake",
    )
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--dino-cache", type=Path)
    parser.add_argument("--openfake-cache", type=Path)
    parser.add_argument("--clip-key", default="l10")
    parser.add_argument("--dino-key", default="mean_tokens")
    parser.add_argument("--dino-index-key", default="index")
    parser.add_argument("--label-key", default="y")
    parser.add_argument("--group-key", default="group")
    parser.add_argument("--condition-key", default="condition")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--invert-labels", action="store_true")
    parser.add_argument(
        "--fold-strategy",
        choices=("group", "stratified"),
        default="group",
    )
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--clip-c", type=float, default=0.01)
    parser.add_argument("--dino-c", type=float, default=1.0)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--npz-out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.format == "wildfake":
        if args.clip_cache is None or args.dino_cache is None:
            raise ValueError("wildfake format requires --clip-cache and --dino-cache")
        clip, dino, labels, groups, conditions = _load_wildfake_like(
            clip_path=args.clip_cache,
            dino_path=args.dino_cache,
            clip_key=args.clip_key,
            dino_key=args.dino_key,
            dino_index_key=args.dino_index_key,
            label_key=args.label_key,
            group_key=args.group_key,
            condition_key=args.condition_key,
            invert_labels=args.invert_labels,
        )
        if args.split_column is None:
            train, validation, test = stratified_group_condition_split(
                groups,
                conditions,
                seed=args.seed,
            )
            splits = np.full(len(labels), "train", dtype="<U10")
            splits[validation] = "validation"
            splits[test] = "test"
        else:
            with np.load(args.clip_cache, allow_pickle=False) as clip_zip:
                splits = np.asarray(clip_zip[args.split_column]).astype(str)
            if splits.shape != labels.shape:
                raise ValueError("split column and labels do not align")
        cache_hashes = {
            "clip": _sha256(args.clip_cache),
            "dino": _sha256(args.dino_cache),
        }
    else:
        if args.openfake_cache is None:
            raise ValueError("openfake format requires --openfake-cache")
        clip, dino, labels, groups, conditions = _load_openfake(
            args.openfake_cache
        )
        splits = np.full(len(labels), "train", dtype="<U10")
        splits[1250:] = "validation"
        cache_hashes = {"openfake": _sha256(args.openfake_cache)}

    table = build_oof_score_table(
        clip_features=clip,
        dino_features=dino,
        labels=labels,
        groups=groups,
        domains=np.full(len(labels), args.dataset_id),
        splits=splits,
        clip_c=args.clip_c,
        dino_c=args.dino_c,
        n_splits=args.folds,
        seed=args.seed,
        fold_strategy=args.fold_strategy,
    )
    if args.format == "openfake":
        table.report["source_test_row_count"] = 1250
        table.report["source_test_split"] = "core_test"
    json_path, npz_path = write_oof_outputs(
        table,
        args.json_out,
        args.npz_out,
        dataset_id=args.dataset_id,
        feature_cache_sha256=cache_hashes,
    )
    print(
        json.dumps(
            {"json": str(json_path), "npz": str(npz_path)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
