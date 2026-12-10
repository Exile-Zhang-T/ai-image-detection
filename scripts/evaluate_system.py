#!/usr/bin/env python3
"""Evaluate the routed detector on cached feature splits.

WildFake test uses the full legacy fusion (CLIP L10 + DINO mean). OpenFakeTiny
and Reddit only have CLIP L10 and DINO patch-std cached, so the legacy fallback
there is the frozen CLIP branch, not the fusion. This is stated in the output;
the modern branch and router use CLIP L10 in every domain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, LegacyCalibration, ModernProbe, binary_decision  # noqa: E402


DEFAULT_WILDFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
DEFAULT_WILDFAKE_DINO = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_patch_features_corrected.npz"
)
DEFAULT_OPENFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)
LEGACY = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
MODERN = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
ROUTER = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"
CALIBRATION = REPO / "artifacts/models/legacy_calibration_v1.npz"


def ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities >= lower) & (
            probabilities < upper if index < bins - 1 else probabilities <= upper
        )
        if not np.any(mask):
            continue
        total += float(mask.mean()) * abs(
            float(labels[mask].mean()) - float(probabilities[mask].mean())
        )
    return total


def legacy_clip_score(bundle: dict, clip: np.ndarray) -> np.ndarray:
    mean = np.asarray(bundle["clip_mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(bundle["clip_scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(bundle["clip_coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(bundle["clip_intercept"]).reshape(()))
    logits = ((clip - mean) / scale) @ coef + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def summarize_domain(
    name: str,
    y_ai: np.ndarray,
    legacy_scores: np.ndarray,
    modern_scores: np.ndarray,
    route_logits: np.ndarray,
    router: DomainRouter,
    legacy_calibration: LegacyCalibration,
    modern: ModernProbe,
    legacy_threshold: float,
    *,
    expected_domain: str,
    width: int,
    height: int,
) -> dict:
    y_ai = np.asarray(y_ai, dtype=np.int64)
    routes = np.asarray(
        [
            "legacy" if value < router.low_logit else "modern" if value > router.high_logit else "unknown"
            for value in route_logits
        ]
    )
    decisions = []
    calibrated = []
    scores = []
    thresholds = []
    for index in range(len(y_ai)):
        route = routes[index]
        if route == "unknown":
            decisions.append("abstain")
            calibrated.append(None)
            scores.append(None)
            thresholds.append(None)
            continue
        if route == "legacy":
            score = float(legacy_scores[index])
            threshold = float(legacy_threshold)
            probability = legacy_calibration.calibrated_probability(score)
        else:
            score = float(modern_scores[index])
            threshold = float(modern.threshold)
            logit = float(np.log(np.clip(score, 1e-12, 1 - 1e-12) / (1 - np.clip(score, 1e-12, 1 - 1e-12))))
            probability = float(1.0 / (1.0 + np.exp(-np.clip(logit / modern.temperature, -60, 60))))
        decisions.append(binary_decision(score, threshold))
        calibrated.append(probability)
        scores.append(score)
        thresholds.append(threshold)

    decisions = np.asarray(decisions)
    covered = decisions != "abstain"
    labels_covered = y_ai[covered]
    predicted_ai = (decisions[covered] == "ai").astype(np.int64)
    tpr = (
        float(np.mean(predicted_ai[labels_covered == 1] == 1))
        if np.any(labels_covered == 1)
        else None
    )
    fpr = (
        float(np.mean(predicted_ai[labels_covered == 0] == 1))
        if np.any(labels_covered == 0)
        else None
    )
    accuracy = (
        float(np.mean(predicted_ai == labels_covered)) if covered.any() else None
    )
    tp = int(np.sum((predicted_ai == 1) & (labels_covered == 1)))
    fp = int(np.sum((predicted_ai == 1) & (labels_covered == 0)))
    fn = int(np.sum((predicted_ai == 0) & (labels_covered == 1)))
    tn = int(np.sum((predicted_ai == 0) & (labels_covered == 0)))
    precision = float(tp / (tp + fp)) if tp + fp else None
    recall = float(tp / (tp + fn)) if tp + fn else None
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    scores_covered = np.asarray(
        [value for value, keep in zip(scores, covered) if keep], dtype=np.float64
    )
    pr_auc = float(average_precision_score(labels_covered, scores_covered)) if covered.any() else None
    calibrated_covered = np.asarray(
        [value for value, keep in zip(calibrated, covered) if keep], dtype=np.float64
    )
    coverage = float(covered.mean())
    return {
        "name": name,
        "n": int(len(y_ai)),
        "expected_domain": expected_domain,
        "input_size": [int(width), int(height)],
        "route_legacy": float(np.mean(routes == "legacy")),
        "route_modern": float(np.mean(routes == "modern")),
        "route_unknown": float(np.mean(routes == "unknown")),
        "route_matches_expected": float(
            np.mean(routes == expected_domain)
        ),
        "legacy_auroc": float(roc_auc_score(y_ai, legacy_scores)),
        "modern_auroc": float(roc_auc_score(y_ai, modern_scores)),
        "coverage": coverage,
        "abstain_rate": float(1.0 - coverage),
        "accuracy_covered": accuracy,
        "tpr_at_branch_threshold_covered": tpr,
        "fpr_at_branch_threshold_covered": fpr,
        "precision_at_branch_threshold_covered": precision,
        "recall_at_branch_threshold_covered": recall,
        "f1_at_branch_threshold_covered": f1,
        "pr_auc_covered": pr_auc,
        "confusion_covered": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "ece_calibrated_covered": (
            float(ece(labels_covered, calibrated_covered)) if covered.any() else None
        ),
        "decisions": {
            "ai": int(np.sum(decisions == "ai")),
            "real": int(np.sum(decisions == "real")),
            "abstain": int(np.sum(decisions == "abstain")),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildfake", type=Path, default=DEFAULT_WILDFAKE)
    parser.add_argument("--wildfake-dino", type=Path, default=DEFAULT_WILDFAKE_DINO)
    parser.add_argument("--openfake", type=Path, default=DEFAULT_OPENFAKE)
    parser.add_argument("--output", type=Path, default=REPO / "experiments/system/system_eval.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    legacy_bundle = load_model_bundle(LEGACY)
    modern = ModernProbe.load(MODERN)
    router = DomainRouter.load(ROUTER)
    legacy_calibration = LegacyCalibration.load(CALIBRATION)

    with np.load(args.wildfake, allow_pickle=False) as archive:
        wildfake_clip = np.asarray(archive["l10"], dtype=np.float64)
        wildfake_real = np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    with np.load(args.wildfake_dino, allow_pickle=False) as archive:
        dino = np.asarray(archive["mean_tokens"], dtype=np.float64)
        index = np.asarray(archive["index"], dtype=np.int64)
    order = np.argsort(index)
    dino = dino[order]
    _, _, wildfake_test = stratified_group_condition_split(
        groups, conditions, seed=0
    )
    wildfake_clip_test = wildfake_clip[wildfake_test]
    wildfake_dino_test = dino[wildfake_test]
    wildfake_y_ai = (wildfake_real[wildfake_test] == 0).astype(np.int64)
    wildfake_legacy = late_fusion_score(
        legacy_bundle, wildfake_clip_test, wildfake_dino_test
    )
    wildfake_modern = np.asarray(
        [modern.raw_score(row[None, :]) for row in wildfake_clip_test]
    )
    wildfake_route_logits = router.logits(wildfake_clip_test)

    with np.load(args.openfake, allow_pickle=False) as archive:
        openfake_clip = np.asarray(archive["core_test_l10"], dtype=np.float64)
        openfake_y = np.asarray(archive["core_test_y"], dtype=np.int64)
        reddit_clip = np.asarray(archive["reddit_test_l10"], dtype=np.float64)
        reddit_y = np.asarray(archive["reddit_test_y"], dtype=np.int64)
    openfake_y_ai = (1 - openfake_y).astype(np.int64)
    reddit_y_ai = (1 - reddit_y).astype(np.int64)
    openfake_legacy = legacy_clip_score(legacy_bundle, openfake_clip)
    reddit_legacy = legacy_clip_score(legacy_bundle, reddit_clip)
    openfake_modern = np.asarray([modern.raw_score(row[None, :]) for row in openfake_clip])
    reddit_modern = np.asarray([modern.raw_score(row[None, :]) for row in reddit_clip])
    openfake_route_logits = router.logits(openfake_clip)
    reddit_route_logits = router.logits(reddit_clip)

    report = {
        "schema_version": 1,
        "purpose": "Evaluate the routed detector kernel on cached held-out splits.",
        "protocol": {
            "wildfake": "test split (70/15/15, seed 0); legacy branch = CLIP+DINO mean fusion",
            "openfake": "core_test (generator-disjoint); legacy fallback = frozen CLIP branch because DINO mean is not cached",
            "reddit": "external distribution; legacy fallback = frozen CLIP branch",
            "router": "trained on WildFake train vs OpenFake core_train; test untouched",
            "abstain": "router logit outside [-1, 1] only; no per-image confidence abstain",
        },
        "domains": [
            summarize_domain(
                "WildFake test (legacy)",
                wildfake_y_ai,
                wildfake_legacy,
                wildfake_modern,
                wildfake_route_logits,
                router,
                legacy_calibration,
                modern,
                float(np.asarray(legacy_bundle["threshold"]).reshape(())),
                expected_domain="legacy",
                width=256,
                height=256,
            ),
            summarize_domain(
                "OpenFakeTiny core_test (modern)",
                openfake_y_ai,
                openfake_legacy,
                openfake_modern,
                openfake_route_logits,
                router,
                legacy_calibration,
                modern,
                float(np.asarray(legacy_bundle["threshold"]).reshape(())),
                expected_domain="modern",
                width=1024,
                height=1024,
            ),
            summarize_domain(
                "OpenFakeTiny Reddit (external)",
                reddit_y_ai,
                reddit_legacy,
                reddit_modern,
                reddit_route_logits,
                router,
                legacy_calibration,
                modern,
                float(np.asarray(legacy_bundle["threshold"]).reshape(())),
                expected_domain="modern",
                width=1024,
                height=1024,
            ),
        ],
        "artifacts": {
            "legacy": str(LEGACY),
            "modern": str(MODERN),
            "router": str(ROUTER),
            "calibration": str(CALIBRATION),
        },
        "claim_boundary": [
            "The router is a supervised domain fingerprint; unknown domains must abstain.",
            "OpenFake/Reddit legacy fallback uses CLIP only because DINO mean is not cached; deployment uses fusion.",
            "This evaluation does not include CIFAKE 32x32; see experiments/external/cifake_specialist.json.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
