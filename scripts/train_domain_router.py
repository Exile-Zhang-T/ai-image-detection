#!/usr/bin/env python3
"""Fit the legacy-vs-modern domain router on CLIP L10 features.

The router is a supervised domain fingerprint, not a universal OOD detector.
It is trained on the WildFake train split (legacy) and the OpenFakeTiny
core_train split (modern), calibrated on the corresponding validation splits,
and evaluated once on the held-out WildFake test and OpenFake core_test splits.
Reddit is reported as a separate external distribution.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402


DEFAULT_WILDFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
DEFAULT_OPENFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)
DEFAULT_MODEL = REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz"
DEFAULT_REPORT = REPO / "experiments/system/domain_router.json"
DEFAULT_MODEL_VERSION = "domain-router-legacy-vs-modern-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def logit(probability: float) -> float:
    probability = float(np.clip(probability, 1e-12, 1 - 1e-12))
    return float(np.log(probability / (1 - probability)))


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildfake", type=Path, default=DEFAULT_WILDFAKE)
    parser.add_argument("--openfake", type=Path, default=DEFAULT_OPENFAKE)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--c-grid", default="0.001,0.01,0.1,1.0,10.0")
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    c_grid = tuple(float(value) for value in args.c_grid.split(","))
    if not all(0 < value for value in c_grid):
        raise SystemExit("C values must be positive")

    with np.load(args.wildfake, allow_pickle=False) as archive:
        wildfake_x = np.asarray(archive["l10"], dtype=np.float64)
        wildfake_y = np.asarray(archive["y"], dtype=np.int64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    with np.load(args.openfake, allow_pickle=False) as archive:
        of_train = np.asarray(archive["core_train_l10"], dtype=np.float64)
        of_val = np.asarray(archive["core_validation_l10"], dtype=np.float64)
        of_test = np.asarray(archive["core_test_l10"], dtype=np.float64)
        reddit = np.asarray(archive["reddit_test_l10"], dtype=np.float64)

    wf_train, wf_val, wf_test = stratified_group_condition_split(
        groups, conditions, seed=args.seed
    )
    train_x = np.concatenate([wildfake_x[wf_train], of_train], axis=0)
    train_y = np.concatenate(
        [np.zeros(len(wf_train), dtype=np.int64), np.ones(len(of_train), dtype=np.int64)]
    )
    val_x = np.concatenate([wildfake_x[wf_val], of_val], axis=0)
    val_y = np.concatenate(
        [np.zeros(len(wf_val), dtype=np.int64), np.ones(len(of_val), dtype=np.int64)]
    )

    best = None
    cv_rows = []
    for c_value in c_grid:
        pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "probe",
                    LogisticRegression(
                        C=float(c_value),
                        max_iter=4000,
                        class_weight="balanced",
                        random_state=args.seed,
                    ),
                ),
            ]
        ).fit(train_x, train_y)
        val_probability = pipeline.predict_proba(val_x)[:, 1]
        auc = float(roc_auc_score(val_y, val_probability))
        cv_rows.append({"C": float(c_value), "validation_domain_auroc": auc})
        if best is None or auc > best[0]:
            best = (auc, float(c_value), pipeline)
    assert best is not None
    val_auc, selected_c, pipeline = best
    scaler: StandardScaler = pipeline.named_steps["scale"]
    probe: LogisticRegression = pipeline.named_steps["probe"]

    val_logits = pipeline.decision_function(val_x)
    temperature = fit_temperature(val_logits, val_y)
    val_probability = sigmoid(val_logits / temperature)

    # Route on an absolute logit margin around the 0.5 decision boundary.
    # The two domains are nearly separable, so validation quantiles collapse to
    # 0/1 and would abstain on most modern test images. The margin is fixed
    # before evaluation and is not tuned on test.
    low_logit = -float(args.margin)
    high_logit = float(args.margin)
    low = float(sigmoid(np.asarray(low_logit / temperature)))
    high = float(sigmoid(np.asarray(high_logit / temperature)))

    def route(logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        out = np.full(logits.shape, "unknown", dtype=object)
        out[logits < low_logit] = "legacy"
        out[logits > high_logit] = "modern"
        return out

    def domain_summary(logits: np.ndarray) -> dict:
        logits = np.asarray(logits, dtype=np.float64)
        probability = sigmoid(logits / temperature)
        route_values = route(logits)
        return {
            "n": int(logits.size),
            "p_modern_mean": float(probability.mean()),
            "p_modern_median": float(np.median(probability)),
            "p_modern_p01": float(np.quantile(probability, 0.01)),
            "p_modern_p99": float(np.quantile(probability, 0.99)),
            "logit_mean": float(logits.mean()),
            "logit_p01": float(np.quantile(logits, 0.01)),
            "logit_p99": float(np.quantile(logits, 0.99)),
            "route_legacy": float(np.mean(route_values == "legacy")),
            "route_modern": float(np.mean(route_values == "modern")),
            "route_unknown": float(np.mean(route_values == "unknown")),
        }

    test_x = np.concatenate([wildfake_x[wf_test], of_test], axis=0)
    test_y = np.concatenate(
        [np.zeros(len(wf_test), dtype=np.int64), np.ones(len(of_test), dtype=np.int64)]
    )
    test_logits = pipeline.decision_function(test_x)
    test_probability = sigmoid(test_logits / temperature)
    test_route = route(test_logits)
    test_auroc = float(roc_auc_score(test_y, test_probability))
    # A route is correct when the held-out domain is matched by the chosen branch.
    route_correct = np.where(
        test_y == 1, test_route == "modern", test_route == "legacy"
    )
    test_summary = {
        "auroc": test_auroc,
        "route_accuracy": float(np.mean(route_correct)),
        "route_abstain": float(np.mean(test_route == "unknown")),
        "wildfake_test": domain_summary(test_logits[: len(wf_test)]),
        "openfake_core_test": domain_summary(test_logits[len(wf_test) :]),
    }

    reddit_probability = sigmoid(pipeline.decision_function(reddit) / temperature)
    reddit_summary = domain_summary(pipeline.decision_function(reddit))

    bundle = {
        "mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scale": np.asarray(scaler.scale_, dtype=np.float64),
        "coef": np.asarray(probe.coef_[0], dtype=np.float64),
        "intercept": np.asarray(probe.intercept_[0], dtype=np.float64),
        "temperature": np.asarray(temperature, dtype=np.float64),
        "low_threshold": np.asarray(low, dtype=np.float64),
        "high_threshold": np.asarray(high, dtype=np.float64),
        "low_logit": np.asarray(low_logit, dtype=np.float64),
        "high_logit": np.asarray(high_logit, dtype=np.float64),
        "selected_c": np.asarray(selected_c, dtype=np.float64),
        "model_version": np.asarray(DEFAULT_MODEL_VERSION),
        "feature": np.asarray("clip_l10"),
        "label_map": np.asarray(["legacy", "modern"]),
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.model_out, **bundle)

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Fit a supervised legacy-vs-modern domain router for the routed "
            "detector kernel."
        ),
        "protocol": {
            "wildfake_train": int(len(wf_train)),
            "wildfake_validation": int(len(wf_val)),
            "wildfake_test": int(len(wf_test)),
            "openfake_train": int(len(of_train)),
            "openfake_validation": int(len(of_val)),
            "openfake_test": int(len(of_test)),
            "train": "WildFake train vs OpenFakeTiny core_train",
            "validation": "WildFake validation vs OpenFakeTiny core_validation",
            "test": "WildFake test vs OpenFakeTiny core_test",
            "test_used_for_selection": False,
            "thresholds": "absolute logit margin around 0.5; fixed before test",
            "temperature": "NLL temperature scaling on validation",
            "selected_c": selected_c,
            "c_grid": list(c_grid),
            "seed": args.seed,
        },
        "cv": cv_rows,
        "validation": {
            "domain_auroc": val_auc,
            "temperature": temperature,
            "low_threshold": low,
            "high_threshold": high,
            "low_logit": low_logit,
            "high_logit": high_logit,
        },
        "test": test_summary,
        "reddit": reddit_summary,
        "artifact": {
            "path": str(args.model_out),
            "sha256": sha256_file(args.model_out),
            "model_version": DEFAULT_MODEL_VERSION,
        },
        "claim_boundary": [
            "The router separates the two evaluated domains; it is a domain fingerprint, not a universal OOD detector.",
            "Unknown domains must not be forced into either branch.",
            "Router training uses the provided train/validation splits; test is untouched.",
        ],
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
