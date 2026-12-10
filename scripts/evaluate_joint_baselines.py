"""Evaluate joint CLIP+DINO probes as mandatory single-model controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.eval.metrics import tpr_at_fpr  # noqa: E402
from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.moe.gate import balanced_sample_weights  # noqa: E402
from aidetect.moe.oof import make_group_folds, make_stratified_folds  # noqa: E402


WILDFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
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


def _load() -> dict[str, np.ndarray]:
    with np.load(WILDFAKE, allow_pickle=False) as archive:
        wildfake_clip = np.asarray(archive["l10"], dtype=np.float64)
        wildfake_dino = np.asarray(archive["dino"], dtype=np.float64)
        wildfake_labels = 1 - np.asarray(archive["y"], dtype=np.int64)
        wildfake_groups = np.asarray(archive["group"]).astype(str)
        wildfake_conditions = np.asarray(archive["condition"]).astype(str)
    train, validation, test = stratified_group_condition_split(
        wildfake_groups,
        wildfake_conditions,
        seed=0,
    )
    non_test = np.sort(np.concatenate([train, validation]))
    splits = np.full(len(wildfake_labels), "train", dtype="<U10")
    splits[validation] = "validation"
    splits[test] = "test"

    with np.load(OPENFAKE, allow_pickle=False) as archive:
        openfake_clip = np.concatenate(
            [
                np.asarray(archive["core_train_l10"], dtype=np.float64),
                np.asarray(archive["core_validation_l10"], dtype=np.float64),
            ]
        )
        openfake_dino = np.concatenate(
            [
                np.asarray(archive["core_train_dino"], dtype=np.float64),
                np.asarray(archive["core_validation_dino"], dtype=np.float64),
            ]
        )
        openfake_labels = 1 - np.concatenate(
            [
                np.asarray(archive["core_train_y"], dtype=np.int64),
                np.asarray(archive["core_validation_y"], dtype=np.int64),
            ]
        )
        openfake_groups = np.concatenate(
            [
                np.asarray(archive["core_train_model"]).astype(str),
                np.asarray(archive["core_validation_model"]).astype(str),
            ]
        )

    wildfake_folds = make_group_folds(
        wildfake_groups[non_test],
        wildfake_labels[non_test],
        n_splits=5,
        seed=0,
    )
    openfake_folds = make_stratified_folds(
        openfake_labels,
        n_splits=5,
        seed=0,
    )
    openfake_splits = np.full(len(openfake_labels), "train", dtype="<U10")
    openfake_splits[1250:] = "validation"

    return {
        "features": np.concatenate(
            [
                np.c_[wildfake_clip[non_test], wildfake_dino[non_test]],
                np.c_[openfake_clip, openfake_dino],
            ]
        ),
        "labels": np.concatenate(
            [wildfake_labels[non_test], openfake_labels]
        ),
        "domains": np.concatenate(
            [
                np.full(len(non_test), "wildfake"),
                np.full(len(openfake_labels), "openfake"),
            ]
        ),
        "splits": np.concatenate([splits[non_test], openfake_splits]),
        "generators": np.concatenate(
            [wildfake_groups[non_test], openfake_groups]
        ),
        "fold_ids": np.concatenate([wildfake_folds, openfake_folds]),
    }


def _oof_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    domains: np.ndarray,
    fold_ids: np.ndarray,
    *,
    c_value: float,
    domain_balanced: bool,
) -> np.ndarray:
    predictions = np.full(labels.shape, np.nan, dtype=np.float64)
    for fold_id in np.unique(fold_ids):
        validation = fold_ids == fold_id
        training = ~validation
        scaler = StandardScaler().fit(features[training])
        if domain_balanced:
            class_weight = None
            sample_weight = balanced_sample_weights(
                labels[training],
                domains[training],
            )
        else:
            class_weight = "balanced"
            sample_weight = None
        model = LogisticRegression(
            C=float(c_value),
            max_iter=4000,
            class_weight=class_weight,
            random_state=0,
        ).fit(
            scaler.transform(features[training]),
            labels[training],
            sample_weight=sample_weight,
        )
        predictions[validation] = model.predict_proba(
            scaler.transform(features[validation])
        )[:, 1]
    if not np.isfinite(predictions).all():
        raise RuntimeError("joint OOF generation left missing predictions")
    return predictions


def _evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    domains: np.ndarray,
) -> dict:
    per_domain = {}
    for domain in sorted(np.unique(domains)):
        mask = domains == domain
        per_domain[str(domain)] = {
            "auroc": float(roc_auc_score(labels[mask], scores[mask])),
            "tpr_at_fpr_1pct": tpr_at_fpr(labels[mask], scores[mask], 0.01),
        }
    return {
        "overall": {
            "auroc": float(roc_auc_score(labels, scores)),
            "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
        },
        "per_domain": per_domain,
        "macro_auroc": float(
            np.mean([row["auroc"] for row in per_domain.values()])
        ),
        "macro_tpr_at_fpr_1pct": float(
            np.mean([row["tpr_at_fpr_1pct"] for row in per_domain.values()])
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/joint_baselines.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = _load()
    validation = data["splits"] == "validation"
    validation_labels = data["labels"][validation]
    validation_domains = data["domains"][validation]

    results = {}
    selected_predictions = {}
    for method, domain_balanced in (
        ("feature_concat", False),
        ("joint_domain_balanced", True),
    ):
        candidates = {}
        for c_value in (0.001, 0.01, 0.1, 1.0):
            predictions = _oof_predictions(
                data["features"],
                data["labels"],
                data["domains"],
                data["fold_ids"],
                c_value=c_value,
                domain_balanced=domain_balanced,
            )
            validation_scores = predictions[validation]
            metrics = _evaluate(
                validation_labels,
                validation_scores,
                validation_domains,
            )
            candidates[str(c_value)] = {
                "metrics": metrics,
                "predictions": validation_scores,
            }
        selected_c = max(
            candidates,
            key=lambda key: (
                candidates[key]["metrics"]["macro_auroc"],
                candidates[key]["metrics"]["macro_tpr_at_fpr_1pct"],
            ),
        )
        results[method] = {
            "selected_c": float(selected_c),
            "metrics": candidates[selected_c]["metrics"],
            "c_candidates": {
                key: value["metrics"] for key, value in candidates.items()
            },
        }
        selected_predictions[method] = candidates[selected_c]["predictions"]

    report = {
        "schema_version": 1,
        "evaluation_scope": "OOF validation rows only; test rows unused",
        "test_rows_used": False,
        "feature_protocol": (
            "CLIP layer-10 CLS concatenated with DINOv2 patch std "
            "for both WildFake and OpenFake"
        ),
        "cache_sha256": {
            "wildfake": _sha256(WILDFAKE),
            "openfake": _sha256(OPENFAKE),
        },
        "row_counts": {
            "non_test": int(len(data["labels"])),
            "validation": int(np.sum(validation)),
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
