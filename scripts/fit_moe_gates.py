"""Fit and compare score-level MoE candidates without touching test rows."""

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
from aidetect.moe.gate import (  # noqa: E402
    FixedMeanFusion,
    GlobalWeightFusion,
    ResidualLogisticGate,
    balanced_sample_weights,
    build_gate_features,
    fit_global_weight,
    fit_residual_logistic_gate,
    fit_score_stacker,
)
from aidetect.moe.selective import select_abstain_threshold  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_oof(paths: list[Path]) -> dict[str, np.ndarray]:
    base_names = (
        "domain",
        "generator",
        "split",
        "label_ai",
        "p_clip",
        "p_dino",
        "fold_id",
        "row_index",
    )
    columns = {name: [] for name in base_names}
    columns["quality_features"] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            missing = set(base_names).difference(archive.files)
            if missing:
                raise ValueError(f"{path}: missing OOF fields {sorted(missing)}")
            for name in base_names:
                columns[name].append(np.asarray(archive[name]).copy())
            if "quality_features" in archive.files:
                columns["quality_features"].append(
                    np.asarray(archive["quality_features"]).copy()
                )
            else:
                columns["quality_features"].append(None)
    result = {
        name: np.concatenate(columns[name])
        for name in base_names
    }
    quality = columns["quality_features"]
    if all(value is not None for value in quality):
        result["quality_features"] = np.concatenate(quality)
    elif any(value is not None for value in quality):
        raise ValueError("quality features must be present in every OOF source")
    else:
        result.pop("quality_features", None)
    if np.any(result["split"] == "test"):
        raise ValueError("fit_moe_gates.py refuses OOF files containing test rows")
    return result


def _method_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    domains: np.ndarray,
) -> dict:
    overall = {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }
    per_domain = {}
    for domain in sorted(np.unique(domains)):
        mask = domains == domain
        if len(np.unique(labels[mask])) < 2:
            continue
        per_domain[str(domain)] = {
            "auroc": float(roc_auc_score(labels[mask], scores[mask])),
            "tpr_at_fpr_1pct": tpr_at_fpr(
                labels[mask],
                scores[mask],
                0.01,
            ),
        }
    return {
        "overall": overall,
        "per_domain": per_domain,
        "macro_auroc": float(
            np.mean([row["auroc"] for row in per_domain.values()])
        ),
        "macro_tpr_at_fpr_1pct": float(
            np.mean(
                [row["tpr_at_fpr_1pct"] for row in per_domain.values()]
            )
        ),
    }


def _select_gate(
    train_features: np.ndarray,
    train_clip: np.ndarray,
    train_dino: np.ndarray,
    train_labels: np.ndarray,
    train_domains: np.ndarray,
    validation_features: np.ndarray,
    validation_clip: np.ndarray,
    validation_dino: np.ndarray,
    validation_labels: np.ndarray,
    validation_domains: np.ndarray,
    *,
    c_grid: tuple[float, ...],
    upper_grid: tuple[float, ...],
    feature_names: tuple[str, ...],
    seed: int,
) -> tuple[ResidualLogisticGate, dict, list[dict]]:
    weights = balanced_sample_weights(train_labels, train_domains)
    candidates = []
    fitted: list[tuple[ResidualLogisticGate, dict, dict]] = []
    for c_value in c_grid:
        for upper in upper_grid:
            gate = fit_residual_logistic_gate(
                train_features,
                train_clip,
                train_dino,
                train_labels,
                feature_names=feature_names,
                c_value=c_value,
                upper=upper,
                sample_weight=weights,
                seed=seed,
            )
            scores = gate.predict(
                validation_clip,
                validation_dino,
                validation_features,
            )
            metrics = _method_metrics(
                validation_labels,
                scores,
                validation_domains,
            )
            row = {
                "c": float(c_value),
                "upper": float(upper),
                "macro_auroc": metrics["macro_auroc"],
                "macro_tpr_at_fpr_1pct": metrics[
                    "macro_tpr_at_fpr_1pct"
                ],
                "per_domain_auroc": {
                    key: value["auroc"]
                    for key, value in metrics["per_domain"].items()
                },
            }
            candidates.append(row)
            fitted.append((gate, metrics, row))

    best = max(
        fitted,
        key=lambda item: (
            item[2]["macro_auroc"],
            min(item[2]["per_domain_auroc"].values()),
            item[2]["macro_tpr_at_fpr_1pct"],
        ),
    )
    return best[0], best[2], candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, action="append", required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--artifact-npz", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--c-grid", default="0.001,0.01,0.1,1.0")
    parser.add_argument("--upper-grid", default="0.25,0.5")
    parser.add_argument("--use-fold-calibration", action="store_true")
    parser.add_argument("--ignore-quality", action="store_true")
    parser.add_argument("--target-answered-error", type=float, default=0.25)
    parser.add_argument("--minimum-coverage", type=float, default=0.8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = _load_oof(args.oof)
    train_pool = data["split"] == "train"
    validation = data["split"] == "validation"
    if args.use_fold_calibration:
        calibration = train_pool & (data["fold_id"] == 0)
        train = train_pool & (data["fold_id"] != 0)
    else:
        calibration = np.zeros_like(train_pool)
        train = train_pool
    if not np.any(train) or not np.any(validation):
        raise ValueError("OOF data must contain train and validation rows")

    train_labels = data["label_ai"][train].astype(np.int64)
    validation_labels = data["label_ai"][validation].astype(np.int64)
    train_domains = data["domain"][train].astype(str)
    validation_domains = data["domain"][validation].astype(str)
    train_clip = data["p_clip"][train]
    train_dino = data["p_dino"][train]
    validation_clip = data["p_clip"][validation]
    validation_dino = data["p_dino"][validation]

    quality_features = (
        None if args.ignore_quality else data.get("quality_features")
    )
    base = build_gate_features(
        data["p_clip"],
        data["p_dino"],
        quality_features=quality_features,
    )
    train_features = base.values[train]
    validation_features = base.values[validation]

    scores = {
        "clip_only": validation_clip,
        "dino_only": validation_dino,
        "fixed_mean": FixedMeanFusion().predict(
            validation_clip,
            validation_dino,
        ),
    }

    global_lam = fit_global_weight(
        train_clip,
        train_dino,
        train_labels,
        sample_weight=balanced_sample_weights(train_labels, train_domains),
    )
    global_model = GlobalWeightFusion(global_lam)
    scores["global_weight"] = global_model.predict(
        validation_clip,
        validation_dino,
    )

    stacker = fit_score_stacker(
        train_clip,
        train_dino,
        train_labels,
        c_value=0.01,
        sample_weight=balanced_sample_weights(train_labels, train_domains),
        seed=args.seed,
    )
    scores["score_stacker"] = stacker.predict(
        validation_clip,
        validation_dino,
    )

    c_grid = tuple(float(value) for value in args.c_grid.split(","))
    upper_grid = tuple(float(value) for value in args.upper_grid.split(","))
    gate, selected_gate_row, gate_candidates = _select_gate(
        train_features,
        train_clip,
        train_dino,
        train_labels,
        train_domains,
        validation_features,
        validation_clip,
        validation_dino,
        validation_labels,
        validation_domains,
        c_grid=c_grid,
        upper_grid=upper_grid,
        feature_names=base.feature_names,
        seed=args.seed,
    )
    scores["residual_logistic"] = gate.predict(
        validation_clip,
        validation_dino,
        validation_features,
    )

    abstention = {}
    if np.any(calibration):
        calibration_features = base.values[calibration]
        calibration_labels = data["label_ai"][calibration]
        calibration_scores = {
            "global_weight": global_model.predict(
                data["p_clip"][calibration],
                data["p_dino"][calibration],
            ),
            "residual_logistic": gate.predict(
                data["p_clip"][calibration],
                data["p_dino"][calibration],
                calibration_features,
            ),
        }
        abstention = {
            name: select_abstain_threshold(
                method_scores,
                calibration_labels,
                target_error=args.target_answered_error,
                minimum_coverage=args.minimum_coverage,
            )
            for name, method_scores in calibration_scores.items()
        }

    results = {
        name: _method_metrics(
            validation_labels,
            values,
            validation_domains,
        )
        for name, values in scores.items()
    }
    report = {
        "schema_version": 1,
        "selection_split": "validation",
        "test_rows_used": False,
        "seed": int(args.seed),
        "oof_sources": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in args.oof
        ],
        "row_counts": {
            "train": int(np.sum(train)),
            "validation": int(np.sum(validation)),
            "calibration": int(np.sum(calibration)),
        },
        "abstention_contract": {
            "target_answered_error": float(args.target_answered_error),
            "minimum_coverage": float(args.minimum_coverage),
            "calibration": abstention,
        },
        "abstention_calibration_split": (
            "train/fold_0" if args.use_fold_calibration else None
        ),
        "feature_mode": (
            "full_reliability" if quality_features is not None
            else "score_only_provisional"
        ),
        "feature_names": list(base.feature_names),
        "missing_quality_features": (
            []
            if quality_features is not None
            else [
                "high_frequency_energy",
                "blur_score",
                "jpeg_blockiness_score",
            ]
        ),
        "global_weight": {"lambda": float(global_lam)},
        "score_stacker": {
            "coef": stacker.coef.tolist(),
            "intercept": float(stacker.intercept),
        },
        "residual_logistic": {
            "coef": gate.coef.tolist(),
            "intercept": float(gate.intercept),
            "upper": float(gate.upper),
            "selected": selected_gate_row,
            "candidates": gate_candidates,
        },
        "validation_metrics": results,
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.artifact_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.artifact_npz,
        coef=gate.coef,
        intercept=np.asarray(gate.intercept),
        upper=np.asarray(gate.upper),
        feature_names=np.asarray(gate.feature_names),
        global_lambda=np.asarray(global_lam),
        stacker_coef=stacker.coef,
        stacker_intercept=np.asarray(stacker.intercept),
        global_abstain_threshold=np.asarray(
            abstention.get("global_weight", {}).get("threshold")
            if abstention.get("global_weight", {}).get("threshold") is not None
            else np.nan
        ),
        residual_abstain_threshold=np.asarray(
            abstention.get("residual_logistic", {}).get("threshold")
            if abstention.get("residual_logistic", {}).get("threshold") is not None
            else np.nan
        ),
    )
    report["artifact"] = {
        "path": str(args.artifact_npz),
        "sha256": _sha256(args.artifact_npz),
    }
    args.report_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(args.report_json),
                "artifact": str(args.artifact_npz),
                "selected_gate": selected_gate_row,
                "validation_metrics": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
