"""Build a consistent cross-domain OOF set using cached reliability proxies."""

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


UNCHARTED = Path("/Users/zhangjintong/HKUST/HKUST-CV/Uncharted")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stratified_three_way(
    labels: np.ndarray,
    *,
    validation_fraction: float = 0.15,
    unused_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train: list[int] = []
    validation: list[int] = []
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        n_unused = max(1, int(round(unused_fraction * len(indices))))
        n_validation = max(1, int(round(validation_fraction * len(indices))))
        end = len(indices) - n_unused
        train.extend(indices[: end - n_validation].tolist())
        validation.extend(indices[end - n_validation:end].tolist())
    return (
        np.asarray(sorted(train), dtype=np.int64),
        np.asarray(sorted(validation), dtype=np.int64),
    )


def _fit_probe(features, labels, domains, *, c_value: float, seed: int):
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(
        C=float(c_value),
        max_iter=4000,
        class_weight=None,
        random_state=int(seed),
    ).fit(
        scaler.transform(features),
        labels,
        sample_weight=balanced_sample_weights(labels, domains),
    )
    return scaler, model


def _save_probe(path: Path, scaler, model, *, model_id: str) -> None:
    np.savez_compressed(
        path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=model.coef_[0],
        intercept=model.intercept_,
        model_id=np.asarray(model_id),
    )


def _load_wildfake(proxy_path: Path, *, seed: int) -> dict[str, np.ndarray]:
    with np.load(
        UNCHARTED / "kaggle_outputs/wildfake_features.npz",
        allow_pickle=False,
    ) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        dino = np.asarray(archive["dino"], dtype=np.float64)
        labels = 1 - np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    train, validation, test = stratified_group_condition_split(
        groups,
        conditions,
        seed=seed,
    )
    split = np.full(len(labels), "train", dtype="<U10")
    split[validation] = "validation"
    split[test] = "test"
    selected = np.sort(np.concatenate([train, validation]))
    with np.load(proxy_path, allow_pickle=False) as proxy:
        row_index = np.asarray(proxy["row_index"], dtype=np.int64)
        quality = np.asarray(proxy["features"], dtype=np.float64)
    quality_lookup = {
        int(row): values
        for row, values in zip(row_index, quality, strict=True)
    }
    return {
        "clip": clip[selected],
        "dino": dino[selected],
        "quality": np.stack([quality_lookup[int(row)] for row in selected]),
        "labels": labels[selected],
        "domains": np.full(len(selected), "wildfake"),
        "groups": groups[selected],
        "splits": split[selected],
        "row_index": selected,
        "fold_id": make_group_folds(
            groups[selected],
            labels[selected],
            n_splits=5,
            seed=seed,
        ),
    }


def _load_openfake(proxy_path: Path, *, seed: int) -> dict[str, np.ndarray]:
    with np.load(
        UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
        allow_pickle=False,
    ) as archive:
        clip = np.asarray(archive["core_train_l10"], dtype=np.float64)
        dino = np.asarray(archive["core_train_dino"], dtype=np.float64)
        labels = 1 - np.asarray(archive["core_train_y"], dtype=np.int64)
        groups = np.asarray(archive["core_train_model"]).astype(str)
    with np.load(proxy_path, allow_pickle=False) as proxy:
        quality = np.asarray(proxy["train_features"], dtype=np.float64)
        proxy_labels = np.asarray(proxy["train_y_ai"], dtype=np.int64)
        proxy_groups = np.asarray(proxy["train_model"]).astype(str)
    if not np.array_equal(proxy_labels, labels):
        raise ValueError("OpenFake proxy labels do not align")
    if not np.array_equal(proxy_groups, groups):
        raise ValueError("OpenFake proxy groups do not align")

    train, validation = _stratified_three_way(labels, seed=seed)
    selected = np.sort(np.concatenate([train, validation]))
    selected_set = set(selected.tolist())
    splits = np.asarray(
        ["train" if index in set(train.tolist()) else "validation" for index in selected]
    )
    selected_labels = labels[selected]
    folds = make_stratified_folds(selected_labels, n_splits=5, seed=seed)
    return {
        "clip": clip[selected],
        "dino": dino[selected],
        "quality": quality[selected],
        "labels": selected_labels,
        "domains": np.full(len(selected), "openfake"),
        "groups": groups[selected],
        "splits": splits,
        "row_index": np.asarray(
            [index for index in selected if index in selected_set],
            dtype=np.int64,
        ),
        "fold_id": folds,
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        name: np.concatenate([part[name] for part in parts])
        for name in parts[0]
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wildfake-proxy",
        type=Path,
        default=REPO / "experiments/moe/wildfake_quality_proxy.npz",
    )
    parser.add_argument(
        "--openfake-proxy",
        type=Path,
        default=REPO / "experiments/moe/openfake_quality_proxy.npz",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO / "experiments/moe/oof_scores_proxy.json",
    )
    parser.add_argument(
        "--npz-out",
        type=Path,
        default=REPO / "experiments/moe/oof_scores_proxy.npz",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = _concat(
        [
            _load_wildfake(args.wildfake_proxy, seed=args.seed),
            _load_openfake(args.openfake_proxy, seed=args.seed),
        ]
    )
    clip_scores = np.full(data["labels"].shape, np.nan)
    dino_scores = np.full(data["labels"].shape, np.nan)
    for fold_id in np.unique(data["fold_id"]):
        training = data["fold_id"] != fold_id
        validation = ~training
        clip_scaler, clip_model = _fit_probe(
            data["clip"][training],
            data["labels"][training],
            data["domains"][training],
            c_value=0.01,
            seed=args.seed,
        )
        dino_scaler, dino_model = _fit_probe(
            data["dino"][training],
            data["labels"][training],
            data["domains"][training],
            c_value=1.0,
            seed=args.seed,
        )
        clip_scores[validation] = clip_model.predict_proba(
            clip_scaler.transform(data["clip"][validation])
        )[:, 1]
        dino_scores[validation] = dino_model.predict_proba(
            dino_scaler.transform(data["dino"][validation])
        )[:, 1]
    if not np.isfinite(clip_scores).all() or not np.isfinite(dino_scores).all():
        raise RuntimeError("proxy OOF score generation left missing predictions")

    clip_scaler, clip_model = _fit_probe(
        data["clip"],
        data["labels"],
        data["domains"],
        c_value=0.01,
        seed=args.seed,
    )
    dino_scaler, dino_model = _fit_probe(
        data["dino"],
        data["labels"],
        data["domains"],
        c_value=1.0,
        seed=args.seed,
    )
    clip_artifact = (
        REPO
        / f"artifacts/models/moe_proxy_clip_expert_v1_seed{args.seed}.npz"
    )
    dino_artifact = (
        REPO
        / "artifacts/models/"
        f"moe_proxy_dino_patch_std_expert_v1_seed{args.seed}.npz"
    )
    _save_probe(
        clip_artifact,
        clip_scaler,
        clip_model,
        model_id="moe-proxy-clip-expert-v1",
    )
    _save_probe(
        dino_artifact,
        dino_scaler,
        dino_model,
        model_id="moe-proxy-dino-patch-std-expert-v1",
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
        fold_id=data["fold_id"],
        row_index=data["row_index"],
        quality_features=data["quality"],
    )
    report = {
        "schema_version": 1,
        "seed": int(args.seed),
        "test_rows_used": False,
        "status": "proxy_reliability_variant",
        "dino_representation": "DINOv2 patch standard deviation",
        "row_counts": {
            "non_test": int(len(data["labels"])),
            "wildfake": int(np.sum(data["domains"] == "wildfake")),
            "openfake": int(np.sum(data["domains"] == "openfake")),
        },
        "limitations": [
            "Reliability features are explicit spectral proxies, not exact pixel metrics.",
            "OpenFake core_validation is omitted because the proxy cache covers core_train only.",
        ],
        "sources": {
            "wildfake_proxy": {
                "path": str(args.wildfake_proxy),
                "sha256": _sha256(args.wildfake_proxy),
            },
            "openfake_proxy": {
                "path": str(args.openfake_proxy),
                "sha256": _sha256(args.openfake_proxy),
            },
        },
        "artifacts": {
            "clip": str(clip_artifact),
            "dino_patch_std": str(dino_artifact),
            "oof_npz": str(args.npz_out),
            "oof_sha256": _sha256(args.npz_out),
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
