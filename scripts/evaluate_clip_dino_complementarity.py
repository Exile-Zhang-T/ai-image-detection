"""Evaluate frozen CLIP, DINOv2, fusion, and gate scores on external data."""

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
from aidetect.moe.complementarity import (  # noqa: E402
    complementarity_against_clip,
)
from aidetect.moe.evaluation import family_bootstrap_delta  # noqa: E402
from aidetect.moe.gate import (  # noqa: E402
    FixedMeanFusion,
    GlobalWeightFusion,
    ResidualLogisticGate,
    ScoreStackerFusion,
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


def _load_probe(path: Path) -> dict[str, np.ndarray | float]:
    with np.load(path, allow_pickle=False) as archive:
        return {
            "mean": np.asarray(archive["mean"], dtype=np.float64),
            "scale": np.asarray(archive["scale"], dtype=np.float64),
            "coef": np.asarray(archive["coef"], dtype=np.float64),
            "intercept": float(np.asarray(archive["intercept"]).reshape(())),
        }


def _probe_scores(probe: dict, features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    logits = (
        (features - probe["mean"]) / probe["scale"]
    ) @ probe["coef"] + probe["intercept"]
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _validate_test(
    name: str,
    clip: np.ndarray,
    dino: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> None:
    if clip.ndim != 2 or dino.ndim != 2:
        raise ValueError(f"{name}: features must be two-dimensional")
    if not (len(clip) == len(dino) == len(labels) == len(groups)):
        raise ValueError(f"{name}: feature and metadata rows do not align")
    if not np.isfinite(clip).all() or not np.isfinite(dino).all():
        raise ValueError(f"{name}: non-finite features")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{name}: labels must be binary")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"{name}: both classes are required")
    if np.any(groups == ""):
        raise ValueError(f"{name}: empty group identifier")


def _wildfake_test(
    clip_path: Path,
    dino_path: Path,
    clip_probe: dict,
    dino_probe: dict,
) -> dict:
    with np.load(clip_path, allow_pickle=False) as archive:
        clip_all = np.asarray(archive["l10"], dtype=np.float64)
        raw_labels = np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    with np.load(dino_path, allow_pickle=False) as archive:
        dino_all = np.asarray(archive["mean_tokens"], dtype=np.float64)
        index = np.asarray(archive["index"], dtype=np.int64)
    order = np.argsort(index)
    dino_all = dino_all[order]
    _, _, test = stratified_group_condition_split(groups, conditions, seed=0)
    clip = clip_all[test]
    dino = dino_all[test]
    labels = 1 - raw_labels[test]
    test_groups = groups[test]
    _validate_test("wildfake_test", clip, dino, labels, test_groups)
    return {
        "name": "wildfake_test",
        "clip": clip,
        "dino": dino,
        "labels": labels,
        "groups": test_groups,
        "p_clip": _probe_scores(clip_probe, clip),
        "p_dino": _probe_scores(dino_probe, dino),
    }


def _openfake_test(
    path: Path,
    split_name: str,
    clip_probe: dict,
    dino_probe: dict,
) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive[f"{split_name}_l10"], dtype=np.float64)
        dino = np.asarray(archive[f"{split_name}_dino"], dtype=np.float64)
        labels = 1 - np.asarray(
            archive[f"{split_name}_y"],
            dtype=np.int64,
        )
        groups = np.asarray(archive[f"{split_name}_model"]).astype(str)
    name = "openfake_core_test" if split_name == "core_test" else "openfake_reddit"
    _validate_test(name, clip, dino, labels, groups)
    return {
        "name": name,
        "clip": clip,
        "dino": dino,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_scores(clip_probe, clip),
        "p_dino": _probe_scores(dino_probe, dino),
    }


def _cifake_test(path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clean = np.asarray(archive["clean_test"], dtype=bool)
        clip = np.asarray(archive["clip_l10"], dtype=np.float64)[clean]
        dino = np.asarray(archive["dino_patch_mean"], dtype=np.float64)[clean]
        labels = np.asarray(archive["label_ai"], dtype=np.int64)[clean]
        hashes = np.asarray(archive["image_sha256"]).astype(str)[clean]
    _validate_test("cifake_clean_test", clip, dino, labels, hashes)
    return {
        "name": "cifake_clean_test",
        "clip": clip,
        "dino": dino,
        "labels": labels,
        "groups": hashes,
        "p_clip": _probe_scores(clip_probe, clip),
        "p_dino": _probe_scores(dino_probe, dino),
    }


def _synthbuster_test(path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["clip"], dtype=np.float64)
        dino = np.asarray(archive["dino"], dtype=np.float64)
        labels = np.asarray(archive["label"], dtype=np.int64)
        groups = np.asarray(archive["source"]).astype(str)
    _validate_test("synthbuster_plus", clip, dino, labels, groups)
    return {
        "name": "synthbuster_plus",
        "clip": clip,
        "dino": dino,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_scores(clip_probe, clip),
        "p_dino": _probe_scores(dino_probe, dino),
    }


def _stylegan3_test(path: Path, clip_probe: dict, dino_probe: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        dino = np.asarray(archive["mean_tokens"], dtype=np.float64)
        labels = np.asarray(archive["y"], dtype=np.int64)
        paths = np.asarray(archive["path"]).astype(str)
    groups = np.where(labels == 1, "stylegan3", "real_faces")
    _validate_test("stylegan3", clip, dino, labels, groups)
    if paths.size != len(labels):
        raise ValueError("StyleGAN3 source paths do not align")
    return {
        "name": "stylegan3",
        "clip": clip,
        "dino": dino,
        "labels": labels,
        "groups": groups,
        "p_clip": _probe_scores(clip_probe, clip),
        "p_dino": _probe_scores(dino_probe, dino),
    }


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "rows": int(labels.size),
        "positive": int(np.sum(labels == 1)),
        "negative": int(np.sum(labels == 0)),
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }


def _load_gate(path: Path):
    with np.load(path, allow_pickle=False) as archive:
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
        stacker = ScoreStackerFusion(
            archive["stacker_coef"],
            float(np.asarray(archive["stacker_intercept"]).reshape(())),
        )
    return gate, global_weight, stacker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gate",
        type=Path,
        default=MODELS / "moe_gate_v1_mean_score_only.npz",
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
        "--wildfake-clip",
        type=Path,
        default=UNCHARTED / "kaggle_outputs/wildfake_features.npz",
    )
    parser.add_argument(
        "--wildfake-dino",
        type=Path,
        default=UNCHARTED / "kaggle_outputs/wildfake_patch_features_corrected.npz",
    )
    parser.add_argument(
        "--openfake",
        type=Path,
        default=UNCHARTED / "kaggle_outputs/openfake_tiny_features.npz",
    )
    parser.add_argument(
        "--cifake",
        type=Path,
        default=REPO / "experiments/moe/cifake_test_quality_features.npz",
    )
    parser.add_argument(
        "--synthbuster",
        type=Path,
        default=(
            Path("/Users/zhangjintong/HKUST/ai-image-detection/data/external")
            / "synthbuster_features.npz"
        ),
    )
    parser.add_argument(
        "--stylegan3",
        type=Path,
        default=UNCHARTED / "results/stylegan3_features.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/clip_dino_external_audit.json",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    clip_probe = _load_probe(args.clip_expert)
    dino_probe = _load_probe(args.dino_expert)
    gate, global_weight, stacker = _load_gate(args.gate)
    tests = [
        _wildfake_test(
            args.wildfake_clip,
            args.wildfake_dino,
            clip_probe,
            dino_probe,
        ),
        _openfake_test(
            args.openfake,
            "core_test",
            clip_probe,
            dino_probe,
        ),
        _openfake_test(
            args.openfake,
            "reddit_test",
            clip_probe,
            dino_probe,
        ),
        _cifake_test(args.cifake, clip_probe, dino_probe),
        _synthbuster_test(args.synthbuster, clip_probe, dino_probe),
        _stylegan3_test(args.stylegan3, clip_probe, dino_probe),
    ]

    report = {}
    for test in tests:
        p_clip = test["p_clip"]
        p_dino = test["p_dino"]
        gate_features = build_gate_features(p_clip, p_dino)
        if gate.feature_names != gate_features.feature_names:
            raise ValueError(
                f"{test['name']}: evaluator requires a score-only gate"
            )
        scores = {
            "clip_only": p_clip,
            "dino_only": p_dino,
            "fixed_mean": FixedMeanFusion().predict(p_clip, p_dino),
            "global_weight": global_weight.predict(p_clip, p_dino),
            "score_stacker": stacker.predict(p_clip, p_dino),
            "residual_gate": gate.predict(
                p_clip,
                p_dino,
                gate_features.values,
            ),
        }
        methods = {
            name: {"metrics": _metrics(test["labels"], values)}
            for name, values in scores.items()
        }
        transitions = complementarity_against_clip(test["labels"], scores)
        for name, audit in transitions.items():
            methods[name]["complementarity_vs_clip"] = audit

        bootstraps = {}
        if test["name"] != "cifake_clean_test":
            for name in scores:
                if name == "clip_only":
                    continue
                bootstraps[name] = {}
                for metric in ("auroc", "tpr_at_fpr_1pct"):
                    bootstraps[name][metric] = family_bootstrap_delta(
                        test["labels"],
                        scores["clip_only"],
                        scores[name],
                        test["groups"],
                        metric=metric,
                        draws=args.bootstrap,
                        seed=20261203,
                    )
        report[test["name"]] = {
            "methods": methods,
            "paired_family_bootstrap_vs_clip": bootstraps,
        }

    output = {
        "schema_version": 1,
        "purpose": (
            "Frozen canonical CLIP + DINOv2 mean-token comparison on six "
            "external tests; no external fitting or method selection"
        ),
        "protocol": {
            "label_semantics": {"0": "real", "1": "ai"},
            "primary_metric": "tpr_at_fpr_1pct",
            "test_rows_used_for_selection": False,
            "gate_feature_names": list(gate.feature_names),
        },
        "sources": {
            "gate": {"path": str(args.gate), "sha256": _sha256(args.gate)},
            "clip_expert": {
                "path": str(args.clip_expert),
                "sha256": _sha256(args.clip_expert),
            },
            "dino_expert": {
                "path": str(args.dino_expert),
                "sha256": _sha256(args.dino_expert),
            },
            "wildfake_clip": {
                "path": str(args.wildfake_clip),
                "sha256": _sha256(args.wildfake_clip),
            },
            "wildfake_dino": {
                "path": str(args.wildfake_dino),
                "sha256": _sha256(args.wildfake_dino),
            },
            "openfake": {
                "path": str(args.openfake),
                "sha256": _sha256(args.openfake),
            },
            "cifake": {
                "path": str(args.cifake),
                "sha256": _sha256(args.cifake),
            },
            "synthbuster": {
                "path": str(args.synthbuster),
                "sha256": _sha256(args.synthbuster),
            },
            "stylegan3": {
                "path": str(args.stylegan3),
                "sha256": _sha256(args.stylegan3),
            },
        },
        "tests": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "tests": {
                    name: {
                        method: values["metrics"]
                        for method, values in test["methods"].items()
                    }
                    for name, test in report.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
