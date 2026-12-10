#!/usr/bin/env python3
"""Evaluate the final mean-token system under test-time image degradations.

This is the final-system counterpart of the older degradation_eval.py pilot.
It uses the frozen CLIP L10 + DINO mean fusion, the modern CLIP branch, and the
legacy-vs-modern router, on GenImage sources and ImageNet reals.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, ModernProbe, binary_decision  # noqa: E402
from degradation_eval import degrade  # noqa: E402
from external_validation import FrozenBatchExtractor  # noqa: E402

DATA = REPO / "data/raw"
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}
CONDS = ["clean", "jpeg70", "down0.5", "blur", "noise"]
LEGACY = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
MODERN = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
ROUTER = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"


def prf(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": int(np.sum((pred == 0) & (y == 0)))},
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if precision and recall and precision + recall else None,
    }


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float = 0.01) -> float:
    f, t, _ = roc_curve(y, scores)
    return float(np.interp(fpr, f, t))


def evaluate(condition: str, limit: int, extractor: FrozenBatchExtractor, bundle: dict, modern: ModernProbe, router: DomainRouter) -> dict:
    feats = {}
    for name, (folder, fname, label) in SHARDS.items():
        path = DATA / folder / fname
        images, labels = [], []
        for sample in iter_parquet(path, source=name, label=label, limit=limit):
            images.append(degrade(sample.image, condition))
            labels.append(label)
        clip, dino = extractor.extract_features(images)
        feats[name] = (clip, dino, np.asarray(labels, dtype=np.int64))
        print(condition, name, len(labels), flush=True)

    out = {"condition": condition, "limit_per_source": limit, "targets": {}}
    for target in ["biggan", "adm", "glide"]:
        c, d, yt = feats[target]
        cr, dr, yr = feats["real"]
        clip = np.r_[cr, c]
        dino = np.r_[dr, d]
        y = np.r_[yr, yt]
        legacy = late_fusion_score(bundle, clip, dino)
        modern_scores = np.asarray([modern.raw_score(row[None, :]) for row in clip])
        logits = router.logits(clip)
        routes = np.asarray(
            ["legacy" if v < router.low_logit else "modern" if v > router.high_logit else "unknown" for v in logits]
        )
        decisions = []
        for i, route in enumerate(routes):
            if route == "legacy":
                decisions.append(binary_decision(float(legacy[i]), float(np.asarray(bundle["threshold"]).reshape(()))))
            elif route == "modern":
                decisions.append(binary_decision(float(modern_scores[i]), float(modern.threshold)))
            else:
                decisions.append("abstain")
        decisions = np.asarray(decisions)
        covered = decisions != "abstain"
        pred = (decisions[covered] == "ai").astype(np.int64)
        yc = y[covered]
        out["targets"][target] = {
            "n": int(len(y)),
            "legacy_auroc": float(roc_auc_score(y, legacy)),
            "legacy_tpr_at_1pct": tpr_at_fpr(y, legacy),
            "legacy_at_threshold": prf(y, (legacy > float(np.asarray(bundle["threshold"]).reshape(()))).astype(np.int64)),
            "modern_auroc": float(roc_auc_score(y, modern_scores)),
            "modern_tpr_at_1pct": tpr_at_fpr(y, modern_scores),
            "modern_at_threshold": prf(y, (modern_scores > float(modern.threshold)).astype(np.int64)),
            "coverage": float(covered.mean()),
            "system_at_threshold": prf(yc, pred),
            "routes": {
                "legacy": float(np.mean(routes == "legacy")),
                "modern": float(np.mean(routes == "modern")),
                "unknown": float(np.mean(routes == "unknown")),
            },
        }
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", type=Path, default=REPO / "experiments/system/perturbation_system.json")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    base = load_model_bundle(LEGACY)
    modern = ModernProbe.load(MODERN)
    router = DomainRouter.load(ROUTER)
    extractor = FrozenBatchExtractor(base, device=args.device, allow_download=False)
    report = {
        "schema_version": 1,
        "purpose": "Final mean-token system under JPEG/resample/blur/noise perturbations.",
        "protocol": {
            "data": "ImageNet_val + GenImage BigGAN/ADM/GLIDE, shard 0",
            "limit_per_source": args.limit,
            "conditions": CONDS,
            "branches": "legacy fusion (CLIP L10 + DINO mean), modern CLIP, router",
        },
        "results": [evaluate(cond, args.limit, extractor, base, modern, router) for cond in CONDS],
        "claim_boundary": [
            "Perturbations are synthetic, not social-media laundering.",
            "Limit per source is a sample; full shard not evaluated.",
            "The system remains a functional kernel, not a product.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
