"""Evaluate frozen MoE candidates on OOF validation rows without opening tests."""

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
from aidetect.moe.evaluation import (  # noqa: E402
    coverage_risk_curve,
    family_bootstrap_delta,
)
from aidetect.moe.gate import (  # noqa: E402
    FixedMeanFusion,
    GlobalWeightFusion,
    ResidualLogisticGate,
    ScoreStackerFusion,
    build_gate_features,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_oof(paths: list[Path]) -> dict[str, np.ndarray]:
    names = (
        "domain",
        "generator",
        "split",
        "label_ai",
        "p_clip",
        "p_dino",
        "fold_id",
        "row_index",
    )
    columns = {name: [] for name in names}
    columns["quality_features"] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            missing = set(names).difference(archive.files)
            if missing:
                raise ValueError(f"{path}: missing OOF fields {sorted(missing)}")
            for name in names:
                columns[name].append(np.asarray(archive[name]).copy())
            if "quality_features" in archive.files:
                columns["quality_features"].append(
                    np.asarray(archive["quality_features"]).copy()
                )
            else:
                columns["quality_features"].append(None)
    result = {
        name: np.concatenate(columns[name])
        for name in names
    }
    quality = columns["quality_features"]
    if all(value is not None for value in quality):
        result["quality_features"] = np.concatenate(quality)
    elif any(value is not None for value in quality):
        raise ValueError("quality features must be present in every OOF source")
    else:
        result.pop("quality_features", None)
    if np.any(result["split"] == "test"):
        raise ValueError("evaluation refuses OOF files containing test rows")
    return result


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, action="append", required=True)
    parser.add_argument("--gate-artifact", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = _load_oof(args.oof)
    validation = data["split"] == "validation"
    if not np.any(validation):
        raise ValueError("no validation OOF rows available")

    labels = data["label_ai"][validation].astype(np.int64)
    domains = data["domain"][validation].astype(str)
    generators = data["generator"][validation].astype(str)
    p_clip = data["p_clip"][validation]
    p_dino = data["p_dino"][validation]

    with np.load(args.gate_artifact, allow_pickle=False) as artifact:
        feature_names = tuple(artifact["feature_names"].astype(str).tolist())
        gate = ResidualLogisticGate(
            artifact["coef"],
            float(np.asarray(artifact["intercept"]).reshape(())),
            upper=float(np.asarray(artifact["upper"]).reshape(())),
            feature_names=feature_names,
        )
        global_weight = GlobalWeightFusion(
            float(np.asarray(artifact["global_lambda"]).reshape(()))
        )
        stacker = ScoreStackerFusion(
            artifact["stacker_coef"],
            float(np.asarray(artifact["stacker_intercept"]).reshape(())),
        )
    all_features = build_gate_features(
        data["p_clip"],
        data["p_dino"],
        quality_features=data.get("quality_features"),
    )
    if feature_names != tuple(all_features.feature_names):
        raise ValueError("gate artifact requires quality features not supplied here")
    gate_features = all_features.values[validation]

    scores = {
        "clip_only": p_clip,
        "dino_only": p_dino,
        "fixed_mean": FixedMeanFusion().predict(p_clip, p_dino),
        "global_weight": global_weight.predict(p_clip, p_dino),
        "score_stacker": stacker.predict(p_clip, p_dino),
        "residual_logistic": gate.predict(p_clip, p_dino, gate_features),
    }

    results = {}
    curves = {}
    for name, method_scores in scores.items():
        results[name] = {
            "overall": _metrics(labels, method_scores),
            "per_domain": {},
        }
        for domain in sorted(np.unique(domains)):
            selected = domains == domain
            results[name]["per_domain"][str(domain)] = _metrics(
                labels[selected],
                method_scores[selected],
            )
        curves[name] = {
            "overall": coverage_risk_curve(labels, method_scores),
            "per_domain": {
                str(domain): coverage_risk_curve(
                    labels[domains == domain],
                    method_scores[domains == domain],
                )
                for domain in sorted(np.unique(domains))
            },
        }

    comparisons = {}
    for baseline_name in ("clip_only", "global_weight"):
        comparisons[f"residual_logistic_minus_{baseline_name}"] = {}
        for metric in ("auroc", "tpr_at_fpr_1pct"):
            comparisons[f"residual_logistic_minus_{baseline_name}"][metric] = (
                family_bootstrap_delta(
                    labels,
                    scores[baseline_name],
                    scores["residual_logistic"],
                    generators,
                    metric=metric,
                    draws=args.bootstrap,
                    seed=args.seed,
                )
            )

    report = {
        "schema_version": 1,
        "evaluation_scope": "OOF validation rows only; no external test opened",
        "test_rows_used": False,
        "seed": int(args.seed),
        "row_counts": {
            "validation": int(np.sum(validation)),
            "domains": {
                str(domain): int(np.sum(domains == domain))
                for domain in sorted(np.unique(domains))
            },
        },
        "oof_sources": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in args.oof
        ],
        "gate_artifact": {
            "path": str(args.gate_artifact),
            "sha256": _sha256(args.gate_artifact),
        },
        "methods": results,
        "coverage_risk_curves": curves,
        "paired_family_bootstrap": comparisons,
        "not_run": {
            "feature_concat": "requires raw frozen feature arrays in the combined domains",
            "residual_mlp": "not run because logistic gate did not clear simplicity gate",
            "soft_classifier_mixture": "requires an independently validated third expert",
            "hard_domain_router": "existing router evaluation is separate and frozen",
            "resolution_override_router": "existing router evaluation is separate and frozen",
            "size_only_router": "diagnostic only; not part of the main claim",
            "joint_domain_balanced": "raw feature arrays were not joined into this OOF report",
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(args.report_json),
                "methods": results,
                "comparisons": comparisons,
                "not_run": report["not_run"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
