#!/usr/bin/env python3
"""Prototype few-shot target-domain adaptation on Synthbuster+.

Two splits are reported:

1. **seen-generator / held-out-content**: all 13 generators, but adaptation and
   test use disjoint content IDs (the real/fake pairs share an image_id, so this
   is the minimum valid split).
2. **held-out-generator / held-out-content**: adaptation uses 6 generators,
   test uses the other 7, and content IDs are disjoint.

The adaptation step selects the best candidate branch by target AUROC, fits a
two-parameter Platt calibration, and sets a threshold at the requested target FPR. The test split
is never used for selection, calibration, or thresholding.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.adaptation import (  # noqa: E402
    evaluate_profile,
    fit_target_profile,
    save_profile,
    tpr_at_fpr,
)
from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, LegacyCalibration, ModernProbe, binary_decision  # noqa: E402


DEFAULT_FEATURES = REPO / "data" / "external" / "synthbuster_features.npz"
DEFAULT_OUTPUT = REPO / "experiments" / "system" / "synthbuster_target_adaptation.json"
PROFILE_DIR = REPO / "experiments" / "system" / "target_profiles"
LEGACY = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
MODERN = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
ROUTER = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"
CALIBRATION = REPO / "artifacts/models/legacy_calibration_v1.npz"

ADAPT_GENERATORS = {
    "FLUX.1-dev",
    "SD3-medium",
    "dalle3",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-4",
}


def content_split(image_ids: np.ndarray, seed: int = 0) -> tuple[set[str], set[str]]:
    unique = sorted(set(np.asarray(image_ids).astype(str).tolist()))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    half = len(unique) // 2
    return set(unique[:half]), set(unique[half:])


def legacy_clip_scores(bundle: dict, clip: np.ndarray) -> np.ndarray:
    mean = np.asarray(bundle["clip_mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(bundle["clip_scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(bundle["clip_coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(bundle["clip_intercept"]).reshape(()))
    logits = ((clip - mean) / scale) @ coef + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))


def default_system_metrics(
    clip: np.ndarray,
    dino: np.ndarray,
    labels: np.ndarray,
    *,
    legacy_bundle: dict,
    modern: ModernProbe,
    router: DomainRouter,
    calibration: LegacyCalibration,
) -> dict:
    fusion = late_fusion_score(legacy_bundle, clip, dino)
    modern_scores = np.asarray([modern.raw_score(row[None, :]) for row in clip])
    logits = router.logits(clip)
    routes = np.asarray(
        [
            "legacy" if value < router.low_logit else "modern" if value > router.high_logit else "unknown"
            for value in logits
        ]
    )
    decisions = []
    calibrated = []
    for index, route in enumerate(routes):
        if route == "unknown":
            decisions.append("abstain")
            calibrated.append(None)
        elif route == "legacy":
            score = float(fusion[index])
            threshold = float(np.asarray(legacy_bundle["threshold"]).reshape(()))
            decisions.append(binary_decision(score, threshold))
            calibrated.append(calibration.calibrated_probability(score))
        else:
            score = float(modern_scores[index])
            decisions.append(binary_decision(score, float(modern.threshold)))
            logit = float(np.log(np.clip(score, 1e-12, 1 - 1e-12) / (1 - np.clip(score, 1e-12, 1 - 1e-12))))
            calibrated.append(float(1.0 / (1.0 + np.exp(-np.clip(logit / modern.temperature, -60, 60)))))
    decisions = np.asarray(decisions)
    covered = decisions != "abstain"
    y = labels[covered]
    pred = (decisions[covered] == "ai").astype(np.int64)
    return {
        "coverage": float(covered.mean()),
        "abstain_rate": float(1.0 - covered.mean()),
        "route_legacy": float(np.mean(routes == "legacy")),
        "route_modern": float(np.mean(routes == "modern")),
        "route_unknown": float(np.mean(routes == "unknown")),
        "tpr_at_threshold_covered": float(pred[y == 1].mean()) if np.any(y == 1) else None,
        "fpr_at_threshold_covered": float(pred[y == 0].mean()) if np.any(y == 0) else None,
        "decisions": {
            "ai": int(np.sum(decisions == "ai")),
            "real": int(np.sum(decisions == "real")),
            "abstain": int(np.sum(decisions == "abstain")),
        },
    }


def per_generator_test(
    profile,
    sources: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
) -> list[dict]:
    real_mask = labels == 0
    rows = []
    for source in sorted(set(sources[~real_mask].tolist())):
        fake_mask = sources == source
        mask = fake_mask | real_mask
        y = labels[mask]
        if len(set(y.tolist())) < 2:
            continue
        s = scores[mask]
        predicted = s > profile.threshold_raw
        rows.append(
            {
                "source": source,
                "n_fake": int(fake_mask.sum()),
                "auroc": float(roc_auc_score(y, s)),
                "tpr_at_adapted_threshold": float(predicted[y == 1].mean()),
                "fpr_on_test_reals": float(predicted[y == 0].mean()),
            }
        )
    return rows


def evaluation_block(
    name: str,
    adapt_mask: np.ndarray,
    test_mask: np.ndarray,
    data: dict,
    branch_scores: dict[str, np.ndarray],
    *,
    legacy_bundle: dict,
    modern: ModernProbe,
    router: DomainRouter,
    calibration: LegacyCalibration,
) -> dict:
    labels = data["label"]
    sources = data["source"].astype(str)
    profile = fit_target_profile(
        f"synthbuster-{name}",
        {branch: scores[adapt_mask] for branch, scores in branch_scores.items()},
        labels[adapt_mask],
        target_fpr=0.01,
    )
    profile_path = PROFILE_DIR / f"synthbuster_{name}.json"
    save_profile(profile_path, profile)

    test_scores = branch_scores[profile.branch][test_mask]
    test_labels = labels[test_mask]
    profile_metrics = evaluate_profile(profile, test_scores, test_labels)
    profile_metrics["test_per_generator"] = per_generator_test(
        profile, sources[test_mask], test_labels, test_scores
    )
    operating_curve = []
    for target_fpr in (0.01, 0.05, 0.10):
        curve_profile = fit_target_profile(
            f"synthbuster-{name}-fpr{target_fpr}",
            {branch: scores[adapt_mask] for branch, scores in branch_scores.items()},
            labels[adapt_mask],
            target_fpr=target_fpr,
        )
        curve_scores = branch_scores[curve_profile.branch][test_mask]
        curve_metrics = evaluate_profile(curve_profile, curve_scores, test_labels)
        operating_curve.append(
            {
                "target_fpr": target_fpr,
                "branch": curve_profile.branch,
                "threshold_raw": curve_profile.threshold_raw,
                "test_auroc": curve_metrics["auroc"],
                "test_tpr": curve_metrics["tpr_at_adapted_threshold"],
                "test_fpr": curve_metrics["fpr_at_adapted_threshold"],
                "test_ece_calibrated": curve_metrics["ece_calibrated"],
                "platt_slope": curve_profile.platt_slope,
                "platt_intercept": curve_profile.platt_intercept,
            }
        )
    default = default_system_metrics(
        data["clip"][test_mask],
        data["dino"][test_mask],
        test_labels,
        legacy_bundle=legacy_bundle,
        modern=modern,
        router=router,
        calibration=calibration,
    )
    modern_scores = branch_scores["modern_clip"][test_mask]
    zero_shot = {
        "auroc": float(roc_auc_score(test_labels, modern_scores)),
        "threshold": float(modern.threshold),
        "tpr_at_threshold": float(np.mean(modern_scores[test_labels == 1] > modern.threshold)),
        "fpr_at_threshold": float(np.mean(modern_scores[test_labels == 0] > modern.threshold)),
        "tpr_at_1pct_fpr_oracle": tpr_at_fpr(test_labels, modern_scores, 0.01),
    }
    oracle = {
        "branch": profile.branch,
        "tpr_at_1pct_fpr": tpr_at_fpr(test_labels, test_scores, 0.01),
    }
    return {
        "split": name,
        "adaptation": {
            "n": int(adapt_mask.sum()),
            "real": int(np.sum(labels[adapt_mask] == 0)),
            "fake": int(np.sum(labels[adapt_mask] == 1)),
            "generators": sorted(set(sources[adapt_mask & (labels == 1)].tolist())),
        },
        "test": {
            "n": int(test_mask.sum()),
            "real": int(np.sum(test_labels == 0)),
            "fake": int(np.sum(test_labels == 1)),
            "generators": sorted(set(sources[test_mask & (labels == 1)].tolist())),
        },
        "profile": profile.to_dict(),
        "profile_path": str(profile_path),
        "profile_test": profile_metrics,
        "operating_curve": operating_curve,
        "default_system_test": default,
        "zero_shot_modern_test": zero_shot,
        "oracle_test": oracle,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.features, allow_pickle=False) as archive:
        data = {name: archive[name].copy() for name in archive.files}
    labels = np.asarray(data["label"], dtype=np.int64)
    sources = np.asarray(data["source"]).astype(str)
    image_ids = np.asarray(data["image_id"]).astype(str)
    first_half, second_half = content_split(image_ids, seed=args.seed)

    legacy_bundle = load_model_bundle(LEGACY)
    modern = ModernProbe.load(MODERN)
    router = DomainRouter.load(ROUTER)
    calibration = LegacyCalibration.load(CALIBRATION)

    clip = np.asarray(data["clip"], dtype=np.float64)
    dino = np.asarray(data["dino"], dtype=np.float64)
    branch_scores = {
        "legacy_fusion": late_fusion_score(legacy_bundle, clip, dino).astype(np.float64),
        "legacy_clip": legacy_clip_scores(legacy_bundle, clip),
        "modern_clip": np.asarray([modern.raw_score(row[None, :]) for row in clip]),
    }
    content_adapt = np.isin(image_ids, sorted(first_half))
    content_test = np.isin(image_ids, sorted(second_half))
    real_mask = labels == 0
    adapt_generator_mask = real_mask | np.isin(sources, sorted(ADAPT_GENERATORS))
    test_generator_mask = real_mask | ~np.isin(sources, sorted(ADAPT_GENERATORS))

    seen_split = evaluation_block(
        "seen-generator_heldout-content",
        content_adapt,
        content_test,
        data,
        branch_scores,
        legacy_bundle=legacy_bundle,
        modern=modern,
        router=router,
        calibration=calibration,
    )
    heldout_split = evaluation_block(
        "heldout-generator_heldout-content",
        content_adapt & adapt_generator_mask,
        content_test & test_generator_mask,
        data,
        branch_scores,
        legacy_bundle=legacy_bundle,
        modern=modern,
        router=router,
        calibration=calibration,
    )
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Few-shot target-domain adaptation prototype on Synthbuster+. "
            "Adaptation selects branch, Platt calibration, and 1% FPR threshold; "
            "test is disjoint by content and, for the second split, by generator."
        ),
        "data": {
            "features": str(args.features),
            "rows": int(len(labels)),
            "real": int(np.sum(real_mask)),
            "fake": int(np.sum(~real_mask)),
            "content_ids": int(len(set(image_ids.tolist()))),
        },
        "candidates": ["legacy_fusion", "legacy_clip", "modern_clip"],
        "target_fpr": 0.01,
        "splits": [seen_split, heldout_split],
        "claim_boundary": [
            "Synthbuster+ was already inspected during diagnosis; this is a prototype, not an untouched benchmark.",
            "Adaptation uses labelled target rows; it is not zero-shot.",
            "The held-out-generator split is the stricter estimate; the seen-generator split is the realistic same-domain calibration case.",
            "A profile should only be applied when the caller declares the matching target domain.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
