#!/usr/bin/env python3
"""Fit temperature scaling for the frozen legacy fusion score.

The frozen bundle ranks well but its score is not a calibrated probability.
This script fits one temperature parameter on the WildFake validation split and
writes a separate calibration artifact so the frozen model bundle is untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402
from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402


DEFAULT_CLIP = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
DEFAULT_DINO = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_patch_features_corrected.npz"
)
DEFAULT_BUNDLE = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
DEFAULT_MODEL = REPO / "artifacts/models/legacy_calibration_v1.npz"
DEFAULT_REPORT = REPO / "experiments/system/legacy_calibration.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(probability / (1 - probability))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)

    def nll(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        p = np.clip(sigmoid(logits / temperature), 1e-12, 1 - 1e-12)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    if not result.success:
        raise RuntimeError("temperature scaling failed")
    return float(np.exp(result.x))


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--dino", type=Path, default=DEFAULT_DINO)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.clip, allow_pickle=False) as archive:
        clip = np.asarray(archive["l10"], dtype=np.float64)
        clip_y = np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    with np.load(args.dino, allow_pickle=False) as archive:
        dino = np.asarray(archive["mean_tokens"], dtype=np.float64)
        index = np.asarray(archive["index"], dtype=np.int64)
        dino_y = np.asarray(archive["y"], dtype=np.int64)
    order = np.argsort(index)
    dino = dino[order]
    dino_y = dino_y[order]
    if not np.array_equal(clip_y, dino_y):
        raise SystemExit("CLIP and DINO labels do not align")

    # WildFake cache uses 0=fake and 1=real; the probe uses 1=AI.
    ai_labels = (clip_y == 0).astype(np.int64)
    train, val, test = stratified_group_condition_split(
        groups, conditions, seed=args.seed
    )
    bundle = load_model_bundle(args.bundle)

    def scores(indices: np.ndarray) -> np.ndarray:
        return late_fusion_score(
            bundle, clip[indices], dino[indices]
        ).astype(np.float64)

    val_scores = scores(val)
    test_scores = scores(test)
    temperature = fit_temperature(logit(val_scores), ai_labels[val])
    raw_threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    calibrated_threshold = float(sigmoid(np.asarray(logit(np.asarray(raw_threshold)) / temperature)))

    def metrics(y: np.ndarray, raw: np.ndarray) -> dict:
        calibrated = sigmoid(logit(raw) / temperature)
        return {
            "n": int(len(y)),
            "auroc": float(
                __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(
                    y, raw
                )
            ),
            "ece_raw": float(expected_calibration_error(y, raw)),
            "ece_calibrated": float(expected_calibration_error(y, calibrated)),
            "threshold_raw": raw_threshold,
            "threshold_calibrated": calibrated_threshold,
            "tpr_at_frozen_threshold": float(
                np.mean(raw[y == 1] > raw_threshold)
            ),
            "fpr_at_frozen_threshold": float(
                np.mean(raw[y == 0] > raw_threshold)
            ),
        }

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Fit one temperature for the frozen legacy fusion score.",
        "protocol": {
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
            "temperature_fit_on": "validation only, NLL",
            "test_used_for_fitting": False,
            "seed": args.seed,
        },
        "temperature": temperature,
        "validation": metrics(ai_labels[val], val_scores),
        "test": metrics(ai_labels[test], test_scores),
        "artifact": {
            "path": str(args.model_out),
            "sha256": None,
            "model_version": "legacy-calibration-v1",
        },
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.model_out,
        temperature=np.asarray(temperature, dtype=np.float64),
        threshold_raw=np.asarray(raw_threshold, dtype=np.float64),
        threshold_calibrated=np.asarray(calibrated_threshold, dtype=np.float64),
        model_version=np.asarray("legacy-calibration-v1"),
    )
    report["artifact"]["sha256"] = sha256_file(args.model_out)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
