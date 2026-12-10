"""Build one leakage-safe OOF score set with globally shared experts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.moe.gate import balanced_sample_weights  # noqa: E402
from aidetect.moe.oof import make_group_folds, make_stratified_folds  # noqa: E402


WILDFAKE_CLIP = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
WILDFAKE_DINO = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_patch_features_corrected.npz"
)
OPENFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_probe(features, labels, domains, *, c_value: float):
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(
        C=float(c_value),
        max_iter=4000,
        class_weight=None,
        random_state=0,
    ).fit(
        scaler.transform(features),
        labels,
        sample_weight=balanced_sample_weights(labels, domains),
    )
    return scaler, model


def _predict_probe(scaler, model, features) -> np.ndarray:
    return model.predict_proba(scaler.transform(features))[:, 1]


def _save_probe(path: Path, scaler, model, *, model_id: str) -> None:
    np.savez_compressed(
        path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=model.coef_[0],
        intercept=model.intercept_,
        model_id=np.asarray(model_id),
    )


def _load_wildfake(quality_path: Path | None) -> dict[str, np.ndarray]:
    with np.load(WILDFAKE_CLIP, allow_pickle=False) as clip_zip:
        clip_all = np.asarray(clip_zip["l10"], dtype=np.float64)
        cache_y = np.asarray(clip_zip["y"], dtype=np.int64)
        groups_all = np.asarray(clip_zip["group"]).astype(str)
        conditions = np.asarray(clip_zip["condition"]).astype(str)
    with np.load(WILDFAKE_DINO, allow_pickle=False) as dino_zip:
        dino_all = np.asarray(dino_zip["mean_tokens"], dtype=np.float64)
        index = np.asarray(dino_zip["index"], dtype=np.int64)
    order = np.argsort(index)
    dino_all = dino_all[order]
    labels_all = 1 - cache_y
    train, validation, test = stratified_group_condition_split(
        groups_all,
        conditions,
        seed=0,
    )
    split_all = np.full(len(labels_all), "train", dtype="<U10")
    split_all[validation] = "validation"
    split_all[test] = "test"
    selected = np.sort(np.concatenate([train, validation]))

    if quality_path is None:
        selected_quality = np.empty((len(selected), 0), dtype=np.float64)
    else:
        with np.load(quality_path, allow_pickle=False) as quality:
            quality_row_index = np.asarray(quality["row_index"], dtype=np.int64)
            quality_features = np.asarray(quality["features"], dtype=np.float64)
        quality_lookup = {
            int(row_index): quality_features[position]
            for position, row_index in enumerate(quality_row_index)
        }
        selected_quality = np.stack(
            [quality_lookup[int(index)] for index in selected]
        )
    return {
        "clip": clip_all[selected],
        "dino": dino_all[selected],
        "quality": selected_quality,
        "labels": labels_all[selected],
        "domains": np.full(len(selected), "wildfake"),
        "groups": groups_all[selected],
        "splits": split_all[selected],
        "row_index": selected,
        "fold_ids": make_group_folds(
            groups_all[selected],
            labels_all[selected],
            n_splits=5,
            seed=0,
        ),
    }


def _load_openfake(quality_path: Path | None) -> dict[str, np.ndarray]:
    with np.load(OPENFAKE, allow_pickle=False) as archive:
        clip = np.concatenate(
            [
                np.asarray(archive["core_train_l10"], dtype=np.float64),
                np.asarray(archive["core_validation_l10"], dtype=np.float64),
            ]
        )
        dino = np.concatenate(
            [
                np.asarray(archive["core_train_dino"], dtype=np.float64),
                np.asarray(archive["core_validation_dino"], dtype=np.float64),
            ]
        )
        labels = 1 - np.concatenate(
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
    oof_split = np.asarray(["train"] * 1250 + ["validation"] * 1250)
    oof_row_index = np.arange(2500, dtype=np.int64)
    if quality_path is None:
        quality_values = np.empty((2500, 0), dtype=np.float64)
    else:
        with np.load(quality_path, allow_pickle=False) as quality:
            required = {
                "oof_split",
                "oof_row_index",
                "dino_patch_mean",
                "features",
                "group",
                "y_ai",
            }
            missing = required.difference(quality.files)
            if missing:
                raise ValueError(
                    "OpenFake quality cache is incomplete: "
                    f"{sorted(missing)}"
                )
            stored_split = np.asarray(quality["oof_split"]).astype(str)
            stored_index = np.asarray(
                quality["oof_row_index"],
                dtype=np.int64,
            )
            selected = np.flatnonzero(stored_split != "test")
            selected = selected[np.argsort(stored_index[selected])]
            if len(selected) != 2500:
                raise ValueError(
                    "OpenFake quality cache does not cover 2,500 non-test rows"
                )
            if not np.array_equal(stored_index[selected], np.arange(2500)):
                raise ValueError("OpenFake quality row indices are not contiguous")
            quality_dino = np.asarray(
                quality["dino_patch_mean"],
                dtype=np.float64,
            )[selected]
            quality_values = np.asarray(
                quality["features"],
                dtype=np.float64,
            )[selected]
            quality_groups = np.asarray(quality["group"]).astype(str)[selected]
            quality_labels = np.asarray(
                quality["y_ai"],
                dtype=np.int64,
            )[selected]
        if not np.array_equal(quality_groups, groups):
            raise ValueError("OpenFake quality groups do not align with feature cache")
        if not np.array_equal(quality_labels, labels):
            raise ValueError("OpenFake quality labels do not align with feature cache")
        if not np.array_equal(quality_dino, dino):
            raise ValueError("OpenFake quality DINO features do not align")
        if not np.array_equal(stored_split[selected], oof_split):
            raise ValueError("OpenFake quality split order does not align")
    return {
        "clip": clip,
        "dino": dino,
        "quality": quality_values,
        "labels": labels,
        "domains": np.full(len(labels), "openfake"),
        "groups": groups,
        "splits": oof_split,
        "row_index": oof_row_index,
        "fold_ids": make_stratified_folds(
            labels,
            n_splits=5,
            seed=0,
        ),
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        name: np.concatenate([part[name] for part in parts])
        for name in parts[0]
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wildfake-quality", type=Path)
    parser.add_argument("--openfake-quality", type=Path)
    parser.add_argument("--ignore-quality", action="store_true")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO / "experiments/moe/oof_scores_combined.json",
    )
    parser.add_argument(
        "--npz-out",
        type=Path,
        default=REPO / "experiments/moe/oof_scores_combined.npz",
    )
    parser.add_argument(
        "--clip-artifact",
        type=Path,
        default=REPO / "artifacts/models/moe_clip_expert_v1.npz",
    )
    parser.add_argument(
        "--dino-artifact",
        type=Path,
        default=REPO / "artifacts/models/moe_dino_expert_v1.npz",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.ignore_quality:
        wildfake_quality = None
        openfake_quality = None
    else:
        if args.wildfake_quality is None or args.openfake_quality is None:
            raise ValueError(
                "provide both quality caches or pass --ignore-quality"
            )
        wildfake_quality = args.wildfake_quality
        openfake_quality = args.openfake_quality
    data = _concat(
        [
            _load_wildfake(wildfake_quality),
            _load_openfake(openfake_quality),
        ]
    )
    clip_scores = np.full(data["labels"].shape, np.nan, dtype=np.float64)
    dino_scores = np.full(data["labels"].shape, np.nan, dtype=np.float64)
    for fold_id in np.unique(data["fold_ids"]):
        training = data["fold_ids"] != fold_id
        validation = ~training
        clip_scaler, clip_model = _fit_probe(
            data["clip"][training],
            data["labels"][training],
            data["domains"][training],
            c_value=0.01,
        )
        dino_scaler, dino_model = _fit_probe(
            data["dino"][training],
            data["labels"][training],
            data["domains"][training],
            c_value=1.0,
        )
        clip_scores[validation] = _predict_probe(
            clip_scaler,
            clip_model,
            data["clip"][validation],
        )
        dino_scores[validation] = _predict_probe(
            dino_scaler,
            dino_model,
            data["dino"][validation],
        )
    if not np.isfinite(clip_scores).all() or not np.isfinite(dino_scores).all():
        raise RuntimeError("combined OOF generation left missing predictions")

    clip_scaler, clip_model = _fit_probe(
        data["clip"],
        data["labels"],
        data["domains"],
        c_value=0.01,
    )
    dino_scaler, dino_model = _fit_probe(
        data["dino"],
        data["labels"],
        data["domains"],
        c_value=1.0,
    )
    args.clip_artifact.parent.mkdir(parents=True, exist_ok=True)
    args.dino_artifact.parent.mkdir(parents=True, exist_ok=True)
    _save_probe(
        args.clip_artifact,
        clip_scaler,
        clip_model,
        model_id="moe-clip-expert-v1",
    )
    _save_probe(
        args.dino_artifact,
        dino_scaler,
        dino_model,
        model_id="moe-dino-expert-v1",
    )

    args.npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.npz_out,
        domain=data["domains"],
        generator=data["groups"],
        split=data["splits"],
        label_ai=data["labels"],
        p_clip=clip_scores,
        p_dino=dino_scores,
        fold_id=data["fold_ids"],
        row_index=data["row_index"],
        quality_features=data["quality"],
    )
    report = {
        "schema_version": 1,
        "test_rows_used": False,
        "expert_protocol": (
            "one globally shared CLIP probe and one globally shared DINOv2 "
            "mean-token probe, both fitted with domain-balanced weights"
        ),
        "wildfake_fold_protocol": "group",
        "openfake_fold_protocol": "stratified",
        "row_counts": {
            "non_test": int(len(data["labels"])),
            "wildfake": int(np.sum(data["domains"] == "wildfake")),
            "openfake": int(np.sum(data["domains"] == "openfake")),
        },
        "sources": {
            "wildfake_quality": (
                {
                    "path": str(wildfake_quality),
                    "sha256": _sha256(wildfake_quality),
                }
                if wildfake_quality is not None
                else None
            ),
            "openfake_quality": (
                {
                    "path": str(openfake_quality),
                    "sha256": _sha256(openfake_quality),
                }
                if openfake_quality is not None
                else None
            ),
        },
        "artifacts": {
            "clip": {
                "path": str(args.clip_artifact),
                "sha256": _sha256(args.clip_artifact),
            },
            "dino": {
                "path": str(args.dino_artifact),
                "sha256": _sha256(args.dino_artifact),
            },
            "oof_npz": {
                "path": str(args.npz_out),
                "sha256": _sha256(args.npz_out),
            },
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
