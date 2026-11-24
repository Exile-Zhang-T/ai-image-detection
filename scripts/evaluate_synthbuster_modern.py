#!/usr/bin/env python3
"""Secondary external check: modern branch and router on Synthbuster+.

Synthbuster+ was already inspected during the negative-transfer diagnosis, so
this is a secondary external check, not an untouched benchmark. No model,
threshold, or calibration is fitted on it. The script extracts CLIP L10 and
DINOv2 mean features with the frozen preprocessing contract, then compares:

1. the frozen legacy fusion;
2. the modern CLIP branch;
3. the routed system (legacy / modern / abstain).

The output is a JSON report under ``experiments/system/``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, LegacyCalibration, ModernProbe, binary_decision  # noqa: E402


DEFAULT_DATA = REPO / "data" / "external" / "synthbuster_plus" / "data"
DEFAULT_FEATURES = REPO / "data" / "external" / "synthbuster_features.npz"
DEFAULT_OUTPUT = REPO / "experiments" / "system" / "synthbuster_modern_eval.json"
LEGACY = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
MODERN = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
ROUTER = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"
CALIBRATION = REPO / "artifacts/models/legacy_calibration_v1.npz"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(target, fpr, tpr))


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


def bootstrap_ci(
    labels: np.ndarray, scores: np.ndarray, *, draws: int, seed: int
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    rng = np.random.RandomState(seed)
    aurocs, tprs = [], []
    for _ in range(draws):
        index = np.concatenate(
            [
                rng.choice(pos, size=pos.size, replace=True),
                rng.choice(neg, size=neg.size, replace=True),
            ]
        )
        y, s = labels[index], scores[index]
        aurocs.append(roc_auc_score(y, s))
        tprs.append(tpr_at_fpr(y, s))
    return {
        "draws": draws,
        "auroc_ci95": [float(np.quantile(aurocs, 0.025)), float(np.quantile(aurocs, 0.975))],
        "tpr_at_1pct_fpr_ci95": [float(np.quantile(tprs, 0.025)), float(np.quantile(tprs, 0.975))],
    }


def load_or_extract_features(
    data_dir: Path,
    features_path: Path,
    *,
    batch_size: int,
    device: str,
    allow_download: bool,
    limit: int | None,
) -> dict[str, np.ndarray]:
    if features_path.is_file():
        with np.load(features_path, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}

    external_validation = load_module(
        "external_validation", REPO / "scripts" / "external_validation.py"
    )
    files = sorted(data_dir.glob("test-*.parquet"))
    if not files:
        raise SystemExit(f"no Synthbuster parquet files under {data_dir}")
    bundle = load_model_bundle(LEGACY)
    extractor = external_validation.FrozenBatchExtractor(
        bundle, device=device, allow_download=allow_download
    )
    clips, dinos, labels, sources, image_ids = [], [], [], [], []
    seen = 0
    import pyarrow.parquet as pq

    for file_index, path in enumerate(files, start=1):
        parquet = pq.ParquetFile(path)
        print(f"[{file_index}/{len(files)}] {path.name}: {parquet.metadata.num_rows} rows", flush=True)
        for batch in parquet.iter_batches(batch_size=batch_size):
            images = []
            rows_meta = []
            for row in batch.to_pylist():
                if limit is not None and seen >= limit:
                    break
                seen += 1
                image, y_fake, source, image_id, *_ = external_validation.decode_row(
                    row, "synthbuster"
                )
                images.append(image)
                rows_meta.append((int(y_fake), str(source), str(image_id)))
            if not images:
                continue
            clip, dino = extractor.extract_features(images)
            clips.append(clip)
            dinos.append(dino)
            labels.extend(item[0] for item in rows_meta)
            sources.extend(item[1] for item in rows_meta)
            image_ids.extend(item[2] for item in rows_meta)
    arrays = {
        "clip": np.concatenate(clips).astype(np.float32),
        "dino": np.concatenate(dinos).astype(np.float32),
        "label": np.asarray(labels, dtype=np.int64),
        "source": np.asarray(sources),
        "image_id": np.asarray(image_ids),
    }
    features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(features_path, **arrays)
    return arrays


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = load_or_extract_features(
        args.data_dir,
        args.features,
        batch_size=args.batch_size,
        device=args.device,
        allow_download=args.allow_download,
        limit=args.limit,
    )
    clip = np.asarray(data["clip"], dtype=np.float64)
    dino = np.asarray(data["dino"], dtype=np.float64)
    labels = np.asarray(data["label"], dtype=np.int64)
    sources = np.asarray(data["source"]).astype(str)

    legacy_bundle = load_model_bundle(LEGACY)
    modern = ModernProbe.load(MODERN)
    router = DomainRouter.load(ROUTER)
    calibration = LegacyCalibration.load(CALIBRATION)

    legacy_fusion = late_fusion_score(legacy_bundle, clip, dino)
    legacy_clip_mean = np.asarray(legacy_bundle["clip_mean"], dtype=np.float64)
    legacy_clip_scale = np.asarray(legacy_bundle["clip_scale"], dtype=np.float64)
    legacy_clip_coef = np.asarray(legacy_bundle["clip_coef"], dtype=np.float64)
    legacy_clip_intercept = float(np.asarray(legacy_bundle["clip_intercept"]).reshape(()))
    legacy_clip = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                ((clip - legacy_clip_mean) / legacy_clip_scale) @ legacy_clip_coef
                + legacy_clip_intercept,
                -60,
                60,
            )
        )
    )
    modern_scores = np.asarray([modern.raw_score(row[None, :]) for row in clip])
    route_logits = router.logits(clip)
    routes = np.asarray(
        [
            "legacy" if value < router.low_logit else "modern" if value > router.high_logit else "unknown"
            for value in route_logits
        ]
    )

    def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> dict:
        out = {
            "n": int(labels.size),
            "auroc": float(roc_auc_score(labels, scores)),
            "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores),
            "mean_real_score": float(scores[labels == 0].mean()),
            "mean_fake_score": float(scores[labels == 1].mean()),
        }
        if threshold is not None:
            predicted = scores > threshold
            out["threshold"] = float(threshold)
            out["tpr_at_threshold"] = float(predicted[labels == 1].mean())
            out["fpr_at_threshold"] = float(predicted[labels == 0].mean())
        return out

    decisions = []
    calibrated = []
    for index in range(len(labels)):
        route = routes[index]
        if route == "unknown":
            decisions.append("abstain")
            calibrated.append(None)
            continue
        if route == "legacy":
            score = float(legacy_fusion[index])
            threshold = float(np.asarray(legacy_bundle["threshold"]).reshape(()))
            probability = calibration.calibrated_probability(score)
        else:
            score = float(modern_scores[index])
            threshold = float(modern.threshold)
            logit = float(np.log(np.clip(score, 1e-12, 1 - 1e-12) / (1 - np.clip(score, 1e-12, 1 - 1e-12))))
            probability = float(1.0 / (1.0 + np.exp(-np.clip(logit / modern.temperature, -60, 60))))
        decisions.append(binary_decision(score, threshold))
        calibrated.append(probability)
    decisions = np.asarray(decisions)
    covered = decisions != "abstain"
    y_covered = labels[covered]
    predicted_ai = (decisions[covered] == "ai").astype(np.int64)
    calibrated_covered = np.asarray(
        [value for value, keep in zip(calibrated, covered) if keep], dtype=np.float64
    )

    per_source = []
    real_mask = labels == 0
    for source in sorted(set(sources[~real_mask].tolist())):
        mask = (sources == source) | real_mask
        y = labels[mask]
        per_source.append(
            {
                "source": source,
                "n_fake": int(np.sum(sources == source)),
                "legacy_fusion_auroc": float(roc_auc_score(y, legacy_fusion[mask])),
                "modern_auroc": float(roc_auc_score(y, modern_scores[mask])),
                "legacy_fusion_tpr_at_1pct": tpr_at_fpr(y, legacy_fusion[mask]),
                "modern_tpr_at_1pct": tpr_at_fpr(y, modern_scores[mask]),
            }
        )

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Secondary external check of the modern branch and routed system on "
            "Synthbuster+. The dataset was already inspected during the earlier "
            "negative-transfer diagnosis; no model, threshold, or calibration "
            "was fitted on it."
        ),
        "data": {
            "rows": int(len(labels)),
            "real": int(np.sum(labels == 0)),
            "fake": int(np.sum(labels == 1)),
            "sources": dict(Counter(sources.tolist())),
            "features": str(args.features),
        },
        "legacy_fusion": metrics(labels, legacy_fusion, float(np.asarray(legacy_bundle["threshold"]).reshape(()))),
        "legacy_clip": metrics(labels, legacy_clip),
        "modern_branch": metrics(labels, modern_scores, float(modern.threshold)),
        "router": {
            "route_legacy": float(np.mean(routes == "legacy")),
            "route_modern": float(np.mean(routes == "modern")),
            "route_unknown": float(np.mean(routes == "unknown")),
        },
        "system": {
            "coverage": float(covered.mean()),
            "abstain_rate": float(1.0 - covered.mean()),
            "tpr_at_threshold_covered": float(predicted_ai[y_covered == 1].mean()) if np.any(y_covered == 1) else None,
            "fpr_at_threshold_covered": float(predicted_ai[y_covered == 0].mean()) if np.any(y_covered == 0) else None,
            "accuracy_covered": float(np.mean(predicted_ai == y_covered)) if covered.any() else None,
            "ece_calibrated_covered": float(ece(y_covered, calibrated_covered)) if covered.any() else None,
            "decisions": dict(Counter(decisions.tolist())),
        },
        "per_source": per_source,
        "bootstrap": {
            "legacy_fusion": bootstrap_ci(labels, legacy_fusion, draws=args.bootstrap, seed=args.seed),
            "modern_branch": bootstrap_ci(labels, modern_scores, draws=args.bootstrap, seed=args.seed),
        },
        "claim_boundary": [
            "Secondary external check; Synthbuster+ was already inspected during diagnosis.",
            "No model, threshold, or calibration was fitted on this data.",
            "The routed system may abstain; coverage is reported separately from accuracy.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
