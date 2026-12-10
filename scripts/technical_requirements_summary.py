#!/usr/bin/env python3
"""Compile evidence for the Topic-6 technical requirements.

Reads existing frozen result JSONs and cached features. It does not train or
change any model; the output is a compact audit table for the report/pre.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.inference import late_fusion_score, load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, ModernProbe, binary_decision  # noqa: E402

LEGACY = REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
MODERN = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
ROUTER = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"
SYNTH = REPO / "data/external/synthbuster_features.npz"


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def from_confusion(c: dict) -> dict:
    return prf(int(c["true_positive"]), int(c["false_positive"]), int(c["false_negative"]))


def synthbuster_system() -> dict:
    with np.load(SYNTH, allow_pickle=False) as z:
        clip = np.asarray(z["clip"], dtype=np.float64)
        dino = np.asarray(z["dino"], dtype=np.float64)
        y = np.asarray(z["label"], dtype=np.int64)
    legacy = load_model_bundle(LEGACY)
    modern = ModernProbe.load(MODERN)
    router = DomainRouter.load(ROUTER)
    fusion = late_fusion_score(legacy, clip, dino)
    modern_scores = np.asarray([modern.raw_score(row[None, :]) for row in clip])
    logits = router.logits(clip)
    routes = np.asarray(
        [
            "legacy" if v < router.low_logit else "modern" if v > router.high_logit else "unknown"
            for v in logits
        ]
    )
    decisions = []
    for i, route in enumerate(routes):
        if route == "legacy":
            decisions.append(binary_decision(float(fusion[i]), float(legacy["threshold"])))
        elif route == "modern":
            decisions.append(binary_decision(float(modern_scores[i]), float(modern.threshold)))
        else:
            decisions.append("abstain")
    decisions = np.asarray(decisions)
    covered = decisions != "abstain"
    yc = y[covered]
    pred = (decisions[covered] == "ai").astype(np.int64)
    tp = int(np.sum((pred == 1) & (yc == 1)))
    fp = int(np.sum((pred == 1) & (yc == 0)))
    fn = int(np.sum((pred == 0) & (yc == 1)))
    tn = int(np.sum((pred == 0) & (yc == 0)))
    return {
        "n": int(len(y)),
        "coverage": float(covered.mean()),
        "abstain_rate": float(1 - covered.mean()),
        "route_legacy": float(np.mean(routes == "legacy")),
        "route_modern": float(np.mean(routes == "modern")),
        "route_unknown": float(np.mean(routes == "unknown")),
        "confusion_covered": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        **prf(tp, fp, fn),
    }


def main() -> int:
    system_eval = json.loads((REPO / "experiments/system/system_eval.json").read_text())
    cifake = json.loads((REPO / "experiments/external/cifake_test.json").read_text())
    cifake_spec = json.loads((REPO / "experiments/external/cifake_specialist.json").read_text())
    synth = json.loads((REPO / "experiments/external/synthbuster_test.json").read_text())
    modern_eval = json.loads((REPO / "experiments/system/synthbuster_modern_eval.json").read_text())
    degradation = json.loads((REPO / "experiments/degradation.json").read_text())

    external = {
        "cifake_legacy_fusion": {
            "confusion": cifake["metrics_by_system"]["fusion"]["fixed_threshold_confusion"],
            **from_confusion(cifake["metrics_by_system"]["fusion"]["fixed_threshold_confusion"]),
        },
        "cifake_specialist_fusion": {
            "confusion": cifake_spec["full_specialist_with_ci"]["fusion"]["fixed_threshold_confusion"],
            **from_confusion(cifake_spec["full_specialist_with_ci"]["fusion"]["fixed_threshold_confusion"]),
        },
        "synthbuster_legacy_fusion": {
            "confusion": synth["metrics_by_system"]["fusion"]["fixed_threshold_confusion"],
            **from_confusion(synth["metrics_by_system"]["fusion"]["fixed_threshold_confusion"]),
        },
        "synthbuster_system": synthbuster_system(),
    }

    degradation_summary = {}
    clean = degradation["clean"]
    for target in clean:
        degradation_summary[target] = {
            cond: {
                "auroc": value[target],
                "delta_vs_clean": value[target] - clean[target],
            }
            for cond, value in degradation.items()
        }

    summary = {
        "schema_version": 1,
        "purpose": "Topic-6 technical-requirements evidence table; no model retraining.",
        "system_eval": [
            {
                "name": d["name"],
                "n": d["n"],
                "coverage": d["coverage"],
                "auroc_branch": d.get("legacy_auroc") if d["expected_domain"] == "legacy" else d.get("modern_auroc"),
                "precision": d.get("precision_at_branch_threshold_covered"),
                "recall": d.get("recall_at_branch_threshold_covered"),
                "f1": d.get("f1_at_branch_threshold_covered"),
                "pr_auc": d.get("pr_auc_covered"),
            }
            for d in system_eval["domains"]
        ],
        "external": external,
        "synthbuster_modern": modern_eval["modern_branch"],
        "degradation": degradation_summary,
        "unseen": {
            "modern_new_family": {
                "auroc": 0.9084,
                "tpr_at_1pct": 0.3667,
                "source": "experiments/system/openfake_modern_branch_5seed.json",
            },
            "synthbuster_modern": {
                "auroc": modern_eval["modern_branch"]["auroc"],
                "tpr_at_1pct": modern_eval["modern_branch"]["tpr_at_1pct_fpr"],
            },
            "target_adaptation_heldout_generator": {
                "target_fpr": 0.05,
                "test_tpr": 0.411,
                "test_fpr": 0.04,
                "source": "experiments/system/synthbuster_target_adaptation.json",
            },
        },
        "requirements": {
            "input_jpeg_png_varied": "met",
            "binary_ai_real_confidence": "partial: specialist confidence currently unavailable",
            "robust_multi_generator": "partial: modern 0.959, Synthbuster 0.682, third-domain routing fails",
            "diverse_eval_metrics": "met",
            "heldout_high_performance": "met on covered domains; precision/recall now reported",
            "unseen_emerging": "partial",
            "real_world_perturbations": "partial: legacy/old-baseline degradation only",
        },
        "claim_boundary": [
            "Perturbation results in experiments/degradation.json use the old DINO patch-std fusion, not the final mean-token system.",
            "Synthbuster was inspected during diagnosis; it is a secondary check, not an untouched benchmark.",
            "The specialist confidence field is currently unavailable; this table does not change the system artifact.",
        ],
    }
    out = REPO / "experiments/system/technical_requirements.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
