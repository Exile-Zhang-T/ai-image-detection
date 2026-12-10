"""Evaluate the proxy reliability gate on untouched available test sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.eval.metrics import tpr_at_fpr  # noqa: E402
from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.moe.evaluation import (  # noqa: E402
    coverage_risk_curve,
    family_bootstrap_delta,
)
from aidetect.moe.gate import (  # noqa: E402
    FixedMeanFusion,
    GlobalWeightFusion,
    ResidualLogisticGate,
    build_gate_features,
)


UNCHARTED = Path("/Users/zhangjintong/HKUST/HKUST-CV/Uncharted")
MODELS = REPO / "artifacts/models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_probe(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {
            "mean": np.asarray(archive["mean"], dtype=np.float64),
            "scale": np.asarray(archive["scale"], dtype=np.float64),
            "coef": np.asarray(archive["coef"], dtype=np.float64),
            "intercept": float(np.asarray(archive["intercept"]).reshape(())),
        }


def _probe(probe: dict, features: np.ndarray) -> np.ndarray:
    logits = (
        (np.asarray(features, dtype=np.float64) - probe["mean"])
        / probe["scale"]
    ) @ probe["coef"] + probe["intercept"]
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _wildfake_test(proxy_path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(
        UNCHARTED / "kaggle_outputs/wildfake_features.npz",
        allow_pickle=False,
    ) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        dino = np.asarray(archive["dino"], dtype=np.float64)
        labels = 1 - np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    _, _, test = stratified_group_condition_split(groups, conditions, seed=0)
    with np.load(proxy_path, allow_pickle=False) as proxy:
        row_index = np.asarray(proxy["row_index"], dtype=np.int64)
        quality = np.asarray(proxy["features"], dtype=np.float64)
    lookup = {
        int(row): values
        for row, values in zip(row_index, quality, strict=True)
    }
    return {
        "name": "wildfake_test",
        "labels": labels[test],
        "groups": groups[test],
        "quality": np.stack([lookup[int(row)] for row in test]),
        "p_clip": _probe(clip_probe, clip[test]),
        "p_dino": _probe(dino_probe, dino[test]),
    }


def _openfake_test(proxy_path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(
        UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
        allow_pickle=False,
    ) as archive:
        clip = np.asarray(archive["core_test_l10"], dtype=np.float64)
        dino = np.asarray(archive["core_test_dino"], dtype=np.float64)
        labels = 1 - np.asarray(archive["core_test_y"], dtype=np.int64)
        groups = np.asarray(archive["core_test_model"]).astype(str)
    with np.load(proxy_path, allow_pickle=False) as proxy:
        quality = np.asarray(proxy["test_features"], dtype=np.float64)
        proxy_labels = np.asarray(proxy["test_y_ai"], dtype=np.int64)
        proxy_groups = np.asarray(proxy["test_model"]).astype(str)
    if not np.array_equal(proxy_labels, labels):
        raise ValueError("OpenFake proxy test labels do not align")
    if not np.array_equal(proxy_groups, groups):
        raise ValueError("OpenFake proxy test groups do not align")
    return {
        "name": "openfake_core_test",
        "labels": labels,
        "groups": groups,
        "quality": quality,
        "p_clip": _probe(clip_probe, clip),
        "p_dino": _probe(dino_probe, dino),
    }


def _openfake_reddit(clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(
        UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
        allow_pickle=False,
    ) as archive:
        clip = np.asarray(archive["reddit_test_l10"], dtype=np.float64)
        dino = np.asarray(archive["reddit_test_dino"], dtype=np.float64)
        labels = 1 - np.asarray(archive["reddit_test_y"], dtype=np.int64)
        groups = np.asarray(archive["reddit_test_model"]).astype(str)
    return {
        "name": "openfake_reddit",
        "labels": labels,
        "groups": groups,
        "quality": None,
        "p_clip": _probe(clip_probe, clip),
        "p_dino": _probe(dino_probe, dino),
    }


def _cifake_test(path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clean = np.asarray(archive["clean_test"], dtype=bool)
        labels = np.asarray(archive["label_ai"], dtype=np.int64)[clean]
        quality = np.asarray(archive["features"], dtype=np.float64)[clean]
        clip = np.asarray(archive["clip_l10"], dtype=np.float64)[clean]
        dino = np.asarray(archive["dino_patch_std"], dtype=np.float64)[clean]
    return {
        "name": "cifake_clean_test",
        "labels": labels,
        "groups": None,
        "quality": quality,
        "p_clip": _probe(clip_probe, clip),
        "p_dino": _probe(dino_probe, dino),
    }


def _synthbuster_feature_test(
    path: Path,
    clip_probe: dict,
    dino_probe: dict,
) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["clip"], dtype=np.float64)
        dino = np.asarray(archive["dino"], dtype=np.float64)
        labels = np.asarray(archive["label"], dtype=np.int64)
        groups = np.asarray(archive["source"]).astype(str)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Synthbuster labels must be binary")
    return {
        "name": "synthbuster_plus",
        "labels": labels,
        "groups": groups,
        "quality": None,
        "p_clip": _probe(clip_probe, clip),
        "p_dino": _probe(dino_probe, dino),
    }


def _stylegan3_feature_test(
    path: Path,
    clip_probe: dict,
    dino_probe: dict,
) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        dino = np.asarray(archive["dino"], dtype=np.float64)
        labels = np.asarray(archive["y"], dtype=np.int64)
        paths = np.asarray(archive["path"]).astype(str)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("StyleGAN3 labels must be binary")
    groups = np.where(labels == 1, "stylegan3", "real_faces")
    del paths
    return {
        "name": "stylegan3",
        "labels": labels,
        "groups": groups,
        "quality": None,
        "p_clip": _probe(clip_probe, clip),
        "p_dino": _probe(dino_probe, dino),
    }


def _metrics(labels, scores) -> dict:
    return {
        "rows": int(len(labels)),
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gate",
        type=Path,
        default=MODELS / "moe_gate_v1_proxy_score_only.npz",
    )
    parser.add_argument(
        "--clip-expert",
        type=Path,
        default=MODELS / "moe_proxy_clip_expert_v1.npz",
    )
    parser.add_argument(
        "--dino-expert",
        type=Path,
        default=MODELS / "moe_proxy_dino_patch_std_expert_v1.npz",
    )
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
        "--cifake",
        type=Path,
        default=REPO / "experiments/moe/cifake_test_quality_features.npz",
    )
    parser.add_argument(
        "--synthbuster-features",
        type=Path,
        default=(
            Path("/Users/zhangjintong/HKUST/ai-image-detection/data/external")
            / "synthbuster_features.npz"
        ),
    )
    parser.add_argument(
        "--stylegan3-features",
        type=Path,
        default=(
            Path("/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/results")
            / "stylegan3_features.npz"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/external_evaluation_proxy.json",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    clip_probe = _load_probe(args.clip_expert)
    dino_probe = _load_probe(args.dino_expert)
    with np.load(args.gate, allow_pickle=False) as archive:
        feature_names = tuple(archive["feature_names"].astype(str).tolist())
        gate = ResidualLogisticGate(
            archive["coef"],
            float(np.asarray(archive["intercept"]).reshape(())),
            upper=float(np.asarray(archive["upper"]).reshape(())),
            feature_names=feature_names,
        )
        global_model = GlobalWeightFusion(
            float(np.asarray(archive["global_lambda"]).reshape(()))
        )
    tests = [
        _wildfake_test(args.wildfake_proxy, clip_probe, dino_probe),
        _openfake_test(args.openfake_proxy, clip_probe, dino_probe),
        _openfake_reddit(clip_probe, dino_probe),
        _cifake_test(args.cifake, clip_probe, dino_probe),
        _synthbuster_feature_test(
            args.synthbuster_features,
            clip_probe,
            dino_probe,
        ),
        _stylegan3_feature_test(
            args.stylegan3_features,
            clip_probe,
            dino_probe,
        ),
    ]

    reports = []
    for test in tests:
        features = build_gate_features(
            test["p_clip"],
            test["p_dino"],
            quality_features=(
                test["quality"] if len(feature_names) == 8 else None
            ),
        )
        if features.feature_names != feature_names:
            raise ValueError(f"{test['name']}: feature contract mismatch")
        methods = {
            "clip_only": test["p_clip"],
            "dino_only": test["p_dino"],
            "fixed_mean": FixedMeanFusion().predict(
                test["p_clip"],
                test["p_dino"],
            ),
            "global_weight": global_model.predict(
                test["p_clip"],
                test["p_dino"],
            ),
            "residual_gate": gate.predict(
                test["p_clip"],
                test["p_dino"],
                features.values,
            ),
        }
        bootstrap = (
            {
                "supported": False,
                "reason": "CIFAKE has no generator-family identifiers",
            }
            if test["groups"] is None or test["name"] in {
                "cifake_clean_test",
                "openfake_reddit",
                "stylegan3",
            }
            else {
                "supported": True,
                **{
                    f"residual_gate_minus_{baseline}_{metric}": family_bootstrap_delta(
                        test["labels"],
                        methods[baseline],
                        methods["residual_gate"],
                        test["groups"],
                        metric=metric,
                        draws=args.bootstrap,
                        seed=0,
                    )
                    for baseline in ("clip_only", "global_weight")
                    for metric in ("auroc", "tpr_at_fpr_1pct")
                },
            }
        )
        reports.append(
            {
                "name": test["name"],
                "metrics": {
                    name: _metrics(test["labels"], scores)
                    for name, scores in methods.items()
                },
                "coverage_risk_curves": {
                    name: coverage_risk_curve(test["labels"], scores)
                    for name, scores in methods.items()
                },
                "family_bootstrap": bootstrap,
            }
        )

    report = {
        "schema_version": 1,
        "test_rows_used": True,
        "status": "proxy_reliability_variant",
        "artifacts": {
            "gate_sha256": _sha256(args.gate),
            "clip_expert_sha256": _sha256(args.clip_expert),
            "dino_expert_sha256": _sha256(args.dino_expert),
        },
        "datasets": reports,
        "not_run": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "datasets": [
                    {
                        "name": dataset["name"],
                        "metrics": dataset["metrics"],
                    }
                    for dataset in reports
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
