"""Apply frozen MoE experts and gate to untouched external test sets."""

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
    selective_metrics,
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


def _load_probe(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {
            "mean": np.asarray(archive["mean"], dtype=np.float64),
            "scale": np.asarray(archive["scale"], dtype=np.float64),
            "coef": np.asarray(archive["coef"], dtype=np.float64),
            "intercept": float(np.asarray(archive["intercept"]).reshape(())),
        }


def _probe_score(probe: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    logits = (
        (np.asarray(features, dtype=np.float64) - probe["mean"])
        / probe["scale"]
    ) @ probe["coef"] + probe["intercept"]
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "rows": int(len(labels)),
        "positive": int(np.sum(labels == 1)),
        "negative": int(np.sum(labels == 0)),
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }


def _wildfake_test(
    wildfake_clip: Path,
    wildfake_dino: Path,
    quality_path: Path,
    clip_probe: dict[str, np.ndarray],
    dino_probe: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(wildfake_clip, allow_pickle=False) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        labels = 1 - np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    with np.load(wildfake_dino, allow_pickle=False) as archive:
        dino = np.asarray(archive["mean_tokens"], dtype=np.float64)
        index = np.asarray(archive["index"], dtype=np.int64)
    dino = dino[np.argsort(index)]
    _, _, test = stratified_group_condition_split(groups, conditions, seed=0)
    with np.load(quality_path, allow_pickle=False) as quality:
        quality_features = np.asarray(quality["features"], dtype=np.float64)
        quality_rows = np.asarray(
            quality["row_index"]
            if "row_index" in quality.files
            else np.arange(len(quality_features)),
            dtype=np.int64,
        )
    quality_lookup = {
        int(row): values
        for row, values in zip(quality_rows, quality_features, strict=True)
    }
    return {
        "name": np.asarray("wildfake_test"),
        "clip": clip[test],
        "dino": dino[test],
        "quality": np.stack([quality_lookup[int(row)] for row in test]),
        "labels": labels[test],
        "groups": groups[test],
        "p_clip": _probe_score(clip_probe, clip[test]),
        "p_dino": _probe_score(dino_probe, dino[test]),
    }


def _openfake_test(
    feature_path: Path,
    quality_path: Path,
    split_name: str,
    clip_probe: dict[str, np.ndarray],
    dino_probe: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(feature_path, allow_pickle=False) as archive:
        clip = np.asarray(archive[f"{split_name}_l10"], dtype=np.float64)
        labels = 1 - np.asarray(archive[f"{split_name}_y"], dtype=np.int64)
        groups = np.asarray(archive[f"{split_name}_model"]).astype(str)
    with np.load(quality_path, allow_pickle=False) as quality:
        split = np.asarray(quality["split"]).astype(str)
        mask = split == split_name
        dino = np.asarray(quality["dino_patch_mean"], dtype=np.float64)[mask]
        quality_features = np.asarray(quality["features"], dtype=np.float64)[mask]
        quality_clip = np.asarray(quality["clip_l10"], dtype=np.float64)[mask]
        quality_groups = np.asarray(quality["group"]).astype(str)[mask]
        quality_labels = np.asarray(quality["y_ai"], dtype=np.int64)[mask]
    if not np.array_equal(quality_groups, groups):
        raise ValueError(f"{split_name}: OpenFake quality groups do not align")
    if not np.array_equal(quality_labels, labels):
        raise ValueError(f"{split_name}: OpenFake quality labels do not align")
    return {
        "name": np.asarray(split_name),
        "clip": clip,
        "dino": dino,
        "quality": quality_features,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_score(clip_probe, clip),
        "p_dino": _probe_score(dino_probe, dino),
    }


def _cifake_test(
    path: Path,
    clip_probe: dict[str, np.ndarray],
    dino_probe: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        clean = np.asarray(archive["clean_test"], dtype=bool)
        clip = np.asarray(archive["clip_l10"], dtype=np.float64)[clean]
        dino = np.asarray(archive["dino_patch_mean"], dtype=np.float64)[clean]
        quality = np.asarray(archive["features"], dtype=np.float64)[clean]
        labels = np.asarray(archive["label_ai"], dtype=np.int64)[clean]
        hashes = np.asarray(archive["image_sha256"]).astype(str)[clean]
    return {
        "name": np.asarray("cifake_clean_test"),
        "clip": clip,
        "dino": dino,
        "quality": quality,
        "labels": labels,
        "groups": hashes,
        "p_clip": _probe_score(clip_probe, clip),
        "p_dino": _probe_score(dino_probe, dino),
    }


def _synthbuster_test(
    path: Path,
    clip_probe: dict[str, np.ndarray],
    dino_probe: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["clip_l10"], dtype=np.float64)
        dino = np.asarray(archive["dino_patch_mean"], dtype=np.float64)
        quality = np.asarray(archive["features"], dtype=np.float64)
        labels = np.asarray(archive["label_ai"], dtype=np.int64)
        groups = np.asarray(archive["source"]).astype(str)
    return {
        "name": np.asarray("synthbuster_plus"),
        "clip": clip,
        "dino": dino,
        "quality": quality,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_score(clip_probe, clip),
        "p_dino": _probe_score(dino_probe, dino),
    }


def _stylegan3_test(
    path: Path,
    clip_probe: dict[str, np.ndarray],
    dino_probe: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["clip_l10"], dtype=np.float64)
        dino = np.asarray(archive["dino_patch_mean"], dtype=np.float64)
        quality = np.asarray(archive["features"], dtype=np.float64)
        labels = np.asarray(archive["label_ai"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
    return {
        "name": np.asarray("stylegan3"),
        "clip": clip,
        "dino": dino,
        "quality": quality,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_score(clip_probe, clip),
        "p_dino": _probe_score(dino_probe, dino),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gate",
        type=Path,
        default=MODELS / "moe_gate_v1_full.npz",
    )
    parser.add_argument(
        "--clip-expert",
        type=Path,
        default=MODELS / "moe_clip_expert_v1.npz",
    )
    parser.add_argument(
        "--dino-expert",
        type=Path,
        default=MODELS / "moe_dino_expert_v1.npz",
    )
    parser.add_argument(
        "--wildfake-quality",
        type=Path,
        default=REPO / "experiments/moe/wildfake_quality_features.npz",
    )
    parser.add_argument(
        "--openfake-quality",
        type=Path,
        default=REPO / "experiments/moe/openfake_quality_features.npz",
    )
    parser.add_argument(
        "--cifake-quality",
        type=Path,
        default=REPO / "experiments/moe/cifake_test_quality_features.npz",
    )
    parser.add_argument(
        "--synthbuster-quality",
        type=Path,
        default=REPO / "experiments/moe/synthbuster_quality_features.npz",
    )
    parser.add_argument(
        "--stylegan3-quality",
        type=Path,
        default=REPO / "experiments/moe/stylegan3_quality_features.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/external_evaluation.json",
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
        global_weight = GlobalWeightFusion(
            float(np.asarray(archive["global_lambda"]).reshape(()))
        )
        abstain_thresholds = {}
        for method, key in (
            ("global_weight", "global_abstain_threshold"),
            ("residual_gate", "residual_abstain_threshold"),
        ):
            if key in archive.files:
                value = float(np.asarray(archive[key]).reshape(()))
                abstain_thresholds[method] = value if np.isfinite(value) else None

    tests = [
        _wildfake_test(
            UNCHARTED / "kaggle_outputs/wildfake_features.npz",
            UNCHARTED / "kaggle_outputs/wildfake_patch_features_corrected.npz",
            args.wildfake_quality,
            clip_probe,
            dino_probe,
        ),
        _openfake_test(
            UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
            args.openfake_quality,
            "core_test",
            clip_probe,
            dino_probe,
        ),
        _openfake_test(
            UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
            args.openfake_quality,
            "reddit_test",
            clip_probe,
            dino_probe,
        ),
        _cifake_test(args.cifake_quality, clip_probe, dino_probe),
        _synthbuster_test(args.synthbuster_quality, clip_probe, dino_probe),
        _stylegan3_test(args.stylegan3_quality, clip_probe, dino_probe),
    ]

    reports = []
    for test in tests:
        p_clip = test["p_clip"]
        p_dino = test["p_dino"]
        gate_features = build_gate_features(
            p_clip,
            p_dino,
            quality_features=(
                test["quality"] if len(feature_names) == 8 else None
            ),
        )
        if gate_features.feature_names != feature_names:
            raise ValueError(f"{test['name']}: gate feature contract mismatch")
        method_scores = {
            "clip_only": p_clip,
            "dino_only": p_dino,
            "fixed_mean": FixedMeanFusion().predict(p_clip, p_dino),
            "global_weight": global_weight.predict(p_clip, p_dino),
            "residual_gate": gate.predict(
                p_clip,
                p_dino,
                gate_features.values,
            ),
        }
        metrics = {
            method: _metrics(test["labels"], scores)
            for method, scores in method_scores.items()
        }
        selective = {}
        for method, threshold in abstain_thresholds.items():
            if threshold is None:
                continue
            confidence = np.maximum(
                method_scores[method],
                1.0 - method_scores[method],
            )
            raw = np.where(method_scores[method] >= 0.5, "ai", "real")
            decisions = np.where(confidence >= threshold, raw, "abstain")
            selective[method] = {
                "threshold": threshold,
                **selective_metrics(test["labels"], decisions),
            }
        curves = {
            method: coverage_risk_curve(test["labels"], scores)
            for method, scores in method_scores.items()
        }
        bootstrap = (
            {
                "supported": False,
                "reason": "CIFAKE does not expose generator-family identifiers",
            }
            if str(test["name"]) == "cifake_clean_test"
            else {
                "supported": True,
                **{
                    f"residual_gate_minus_{baseline}_{metric}": family_bootstrap_delta(
                        test["labels"],
                        method_scores[baseline],
                        method_scores["residual_gate"],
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
                "name": str(test["name"]),
                "metrics": metrics,
                "selective": selective,
                "coverage_risk_curve": curves,
                "family_bootstrap": bootstrap,
            }
        )

    report = {
        "schema_version": 1,
        "test_only": True,
        "gate_feature_names": list(feature_names),
        "artifacts": {
            "gate_sha256": _sha256(args.gate),
            "clip_expert_sha256": _sha256(args.clip_expert),
            "dino_expert_sha256": _sha256(args.dino_expert),
        },
        "datasets": reports,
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
