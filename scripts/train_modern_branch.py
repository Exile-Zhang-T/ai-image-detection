#!/usr/bin/env python3
"""Train and evaluate a modern-generator CLIP probe on OpenFakeTiny.

Protocol
--------
The public OpenFakeTiny cache provides disjoint generator splits. We fit on
``core_train`` plus ``core_validation`` and keep ``core_test`` untouched for a
single final evaluation. Within the fit pool we use a deterministic
label x family stratified 80/20 fit/calibration split: C is selected by
5-fold cross-validation on the fit part only, the probe is refit on the fit
part, and the decision threshold / temperature are fitted on the calibration
part only. The test split is never used for fitting, selection, or calibration.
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
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.eval.metrics import tpr_at_fpr  # noqa: E402


DEFAULT_OPENFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)
DEFAULT_MODEL = REPO / "artifacts/models/openfake_modern_clip_v1.npz"
DEFAULT_REPORT = REPO / "experiments/system/openfake_modern_branch.json"
DEFAULT_MODEL_VERSION = "openfake-modern-clip-v1"

FAMILY_PATTERNS = (
    ("illustrious", "illustrious"),
    ("z-image", "z-image"),
    ("flux", "flux"),
    ("gpt-image", "gpt-image"),
    ("midjourney", "midjourney"),
    ("stable-diffusion", "sd"),
    ("sdxl", "sdxl"),
    ("sd-", "sd"),
    ("veo", "veo"),
    ("wan", "wan"),
    ("recraft", "recraft"),
    ("imagen", "imagen"),
    ("dalle", "dalle"),
    ("qwen", "qwen"),
    ("hidream", "hidream"),
    ("ideogram", "ideogram"),
    ("lumina", "lumina"),
    ("aurora", "aurora"),
    ("seedream", "seedream"),
    ("nano-banana", "nano-banana"),
    ("frames", "frames"),
    ("halfmoon", "halfmoon"),
)


def family(name: str) -> str:
    lowered = str(name).lower()
    for needle, label in FAMILY_PATTERNS:
        if needle in lowered:
            return label
    return lowered.split("-")[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_openfake(path: Path, feature_mode: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "core_train_l10",
            "core_train_dino",
            "core_train_y",
            "core_train_model",
            "core_validation_l10",
            "core_validation_dino",
            "core_validation_y",
            "core_validation_model",
            "core_test_l10",
            "core_test_dino",
            "core_test_y",
            "core_test_model",
            "reddit_test_l10",
            "reddit_test_dino",
            "reddit_test_y",
            "reddit_test_model",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"missing OpenFakeTiny fields: {sorted(missing)}")
        data = {name: archive[name].copy() for name in archive.files}

    def features(split: str) -> np.ndarray:
        l10 = np.asarray(data[f"{split}_l10"], dtype=np.float64)
        if feature_mode == "clip":
            return l10
        dino_std = np.asarray(data[f"{split}_dino"], dtype=np.float64)
        if l10.shape[0] != dino_std.shape[0]:
            raise ValueError(f"{split}: CLIP and DINO row counts differ")
        return np.concatenate([l10, dino_std], axis=1)

    # OpenFakeTiny cache stores y=1 for real and y=0 for generated images.
    out = {}
    for split in ("core_train", "core_validation", "core_test", "reddit_test"):
        out[f"{split}_x"] = features(split)
        out[f"{split}_y_ai"] = (1 - np.asarray(data[f"{split}_y"], dtype=np.int64))
        out[f"{split}_model"] = np.asarray(data[f"{split}_model"]).astype(str)
    out["feature_mode"] = np.asarray(feature_mode)
    return out


def stratified_fit_cal_split(
    labels: np.ndarray,
    models: np.ndarray,
    *,
    cal_fraction: float = 0.20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split each label x family cell into fit and calibration rows."""
    if not 0 < cal_fraction < 1:
        raise ValueError("cal_fraction must be between zero and one")
    rng = np.random.RandomState(seed)
    fit: list[int] = []
    cal: list[int] = []
    labels = np.asarray(labels, dtype=np.int64)
    families = np.asarray([family(m) for m in models])
    for label in sorted(set(labels.tolist())):
        for fam in sorted(set(families.tolist())):
            indices = np.flatnonzero((labels == label) & (families == fam))
            if indices.size == 0:
                continue
            rng.shuffle(indices)
            n_cal = int(round(cal_fraction * indices.size))
            n_cal = max(1, min(n_cal, indices.size - 1)) if indices.size >= 2 else 0
            cal.extend(indices[:n_cal].tolist())
            fit.extend(indices[n_cal:].tolist())
    return (
        np.asarray(sorted(fit), dtype=np.int64),
        np.asarray(sorted(cal), dtype=np.int64),
    )


def select_c(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_grid: tuple[float, ...],
    folds: int = 5,
    seed: int = 0,
) -> tuple[float, list[dict]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows: list[dict] = []
    best_c = None
    best_score = -np.inf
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
                        random_state=seed,
                    ),
                ),
            ]
        )
        scores = cross_val_score(
            pipeline, features, labels, cv=splitter, scoring="roc_auc", n_jobs=1
        )
        mean_score = float(np.mean(scores))
        rows.append(
            {
                "C": float(c_value),
                "cv_auroc_mean": mean_score,
                "cv_auroc_std": float(np.std(scores)),
                "folds": [float(v) for v in scores],
            }
        )
        if mean_score > best_score:
            best_score = mean_score
            best_c = float(c_value)
    assert best_c is not None
    return best_c, rows


def fit_probe(
    features: np.ndarray, labels: np.ndarray, c_value: float, seed: int = 0
) -> dict[str, np.ndarray | float]:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "probe",
                LogisticRegression(
                    C=float(c_value),
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    ).fit(features, labels)
    scaler: StandardScaler = pipeline.named_steps["scale"]
    probe: LogisticRegression = pipeline.named_steps["probe"]
    return {
        "mean": scaler.mean_.astype(np.float64),
        "scale": scaler.scale_.astype(np.float64),
        "coef": probe.coef_[0].astype(np.float64),
        "intercept": np.asarray(probe.intercept_[0], dtype=np.float64),
        "selected_c": np.asarray(float(c_value), dtype=np.float64),
    }


def probe_logits(payload: dict[str, np.ndarray | float], features: np.ndarray) -> np.ndarray:
    mean = np.asarray(payload["mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(payload["scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(payload["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(payload["intercept"]).reshape(()))
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    return np.clip(((x - mean) / scale) @ coef + intercept, -60.0, 60.0)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)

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


def bootstrap_ci(
    labels: np.ndarray, scores: np.ndarray, *, draws: int = 1000, seed: int = 0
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
        y = labels[index]
        s = scores[index]
        if len(set(y.tolist())) < 2:
            continue
        aurocs.append(roc_auc_score(y, s))
        tprs.append(tpr_at_fpr(y, s))
    return {
        "draws": draws,
        "auroc_ci95": [
            float(np.quantile(aurocs, 0.025)),
            float(np.quantile(aurocs, 0.975)),
        ],
        "tpr_at_1pct_fpr_ci95": [
            float(np.quantile(tprs, 0.025)),
            float(np.quantile(tprs, 0.975)),
        ],
    }


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    raw_threshold: float,
    calibrated: np.ndarray,
    calibrated_threshold: float,
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predicted_ai = calibrated > calibrated_threshold
    y_ai = labels == 1
    tp = int(np.sum(predicted_ai & y_ai))
    fp = int(np.sum(predicted_ai & ~y_ai))
    tn = int(np.sum(~predicted_ai & ~y_ai))
    fn = int(np.sum(~predicted_ai & y_ai))
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    return {
        "n": int(labels.size),
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores),
        "raw_threshold": float(raw_threshold),
        "calibrated_threshold": float(calibrated_threshold),
        "tpr_at_frozen_threshold": float(tpr),
        "fpr_at_frozen_threshold": float(fpr),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "ece_calibrated": float(expected_calibration_error(labels, calibrated)),
        "mean_real_score": float(scores[labels == 0].mean()),
        "mean_fake_score": float(scores[labels == 1].mean()),
    }


def per_family_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    models: np.ndarray,
    *,
    seen_families: set[str],
) -> list[dict]:
    labels = np.asarray(labels, dtype=np.int64)
    models = np.asarray(models).astype(str)
    real_mask = labels == 0
    rows = []
    for model_name in sorted(set(models[~real_mask].tolist())):
        fake_mask = models == model_name
        mask = fake_mask | real_mask
        y = labels[mask]
        if len(set(y.tolist())) < 2:
            continue
        s = scores[mask]
        rows.append(
            {
                "model": model_name,
                "family": family(model_name),
                "n_fake": int(fake_mask.sum()),
                "seen_family": family(model_name) in seen_families,
                "auroc": float(roc_auc_score(y, s)),
                "tpr_at_1pct_fpr": tpr_at_fpr(y, s),
            }
        )
    return rows


def subset_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    models: np.ndarray,
    *,
    seen_families: set[str],
    new_only: bool,
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    models = np.asarray(models).astype(str)
    real_mask = labels == 0
    if new_only:
        fake_mask = np.asarray([family(m) not in seen_families for m in models]) & ~real_mask
    else:
        fake_mask = np.asarray([family(m) in seen_families for m in models]) & ~real_mask
    mask = fake_mask | real_mask
    if not np.any(fake_mask) or len(set(labels[mask].tolist())) < 2:
        return {"n_fake": int(fake_mask.sum()), "auroc": None, "tpr_at_1pct_fpr": None}
    return {
        "n_fake": int(fake_mask.sum()),
        "auroc": float(roc_auc_score(labels[mask], scores[mask])),
        "tpr_at_1pct_fpr": tpr_at_fpr(labels[mask], scores[mask]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfake", type=Path, default=DEFAULT_OPENFAKE)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--features", choices=("clip", "clip_dino_std"), default="clip")
    parser.add_argument("--cal-fraction", type=float, default=0.20)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model-version", default=None, help="Defaults to a feature-mode suffix"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.openfake.is_file():
        raise SystemExit(f"OpenFakeTiny feature cache not found: {args.openfake}")
    version = args.model_version or (
        DEFAULT_MODEL_VERSION
        if args.features == "clip"
        else "openfake-modern-clip-dino-std-v1"
    )
    data = load_openfake(args.openfake, args.features)

    fit_pool_x = np.concatenate(
        [data["core_train_x"], data["core_validation_x"]], axis=0
    )
    fit_pool_y = np.concatenate(
        [data["core_train_y_ai"], data["core_validation_y_ai"]]
    )
    fit_pool_models = np.concatenate(
        [data["core_train_model"], data["core_validation_model"]]
    )
    fit_index, cal_index = stratified_fit_cal_split(
        fit_pool_y, fit_pool_models, cal_fraction=args.cal_fraction, seed=args.seed
    )
    fit_x, fit_y = fit_pool_x[fit_index], fit_pool_y[fit_index]
    cal_x, cal_y = fit_pool_x[cal_index], fit_pool_y[cal_index]
    if set(np.unique(fit_y).tolist()) != {0, 1}:
        raise SystemExit("fit split must contain both classes")
    if set(np.unique(cal_y).tolist()) != {0, 1}:
        raise SystemExit("calibration split must contain both classes")

    selected_c, cv_rows = select_c(
        fit_x, fit_y, c_grid=(0.001, 0.01, 0.1, 1.0, 10.0), seed=args.seed
    )
    payload = fit_probe(fit_x, fit_y, selected_c, seed=args.seed)
    cal_logits = probe_logits(payload, cal_x)
    cal_scores = sigmoid(cal_logits)
    temperature = fit_temperature(cal_logits, cal_y)
    cal_calibrated = sigmoid(cal_logits / temperature)
    cal_real_scores = cal_scores[cal_y == 0]
    if cal_real_scores.size == 0:
        raise SystemExit("calibration split contains no real images")
    raw_threshold = float(np.quantile(cal_real_scores, 0.99))
    calibrated_threshold = float(sigmoid(np.log(raw_threshold / (1 - raw_threshold)) / temperature))

    bundle = {
        "mean": np.asarray(payload["mean"], dtype=np.float64),
        "scale": np.asarray(payload["scale"], dtype=np.float64),
        "coef": np.asarray(payload["coef"], dtype=np.float64),
        "intercept": np.asarray(payload["intercept"], dtype=np.float64),
        "threshold": np.asarray(raw_threshold, dtype=np.float64),
        "temperature": np.asarray(temperature, dtype=np.float64),
        "calibrated_threshold": np.asarray(calibrated_threshold, dtype=np.float64),
        "selected_c": np.asarray(selected_c, dtype=np.float64),
        "model_version": np.asarray(version),
        "feature": np.asarray(args.features),
        "label_map": np.asarray(["real", "ai"]),
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.model_out, **bundle)

    test_x = data["core_test_x"]
    test_y = data["core_test_y_ai"]
    test_models = data["core_test_model"]
    reddit_x = data["reddit_test_x"]
    reddit_y = data["reddit_test_y_ai"]
    reddit_models = data["reddit_test_model"]

    def evaluate(x, y, models) -> tuple[dict, list[dict], dict]:
        logits = probe_logits(payload, x)
        scores = sigmoid(logits)
        calibrated = sigmoid(logits / temperature)
        metrics = classification_metrics(
            y, scores, raw_threshold, calibrated, calibrated_threshold
        )
        families = sorted(set(family(m) for m in fit_pool_models))
        per_family = per_family_metrics(
            y, scores, models, seen_families=families
        )
        new_family = subset_metrics(
            y, scores, models, seen_families=families, new_only=True
        )
        seen_family = subset_metrics(
            y, scores, models, seen_families=families, new_only=False
        )
        return metrics, per_family, {"new": new_family, "seen": seen_family}

    test_metrics, test_per_family, test_subsets = evaluate(
        test_x, test_y, test_models
    )
    reddit_metrics, reddit_per_family, reddit_subsets = evaluate(
        reddit_x, reddit_y, reddit_models
    )
    test_metrics["bootstrap"] = bootstrap_ci(
        test_y, sigmoid(probe_logits(payload, test_x)), draws=args.bootstrap, seed=args.seed
    )
    reddit_metrics["bootstrap"] = bootstrap_ci(
        reddit_y,
        sigmoid(probe_logits(payload, reddit_x)),
        draws=args.bootstrap,
        seed=args.seed,
    )

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Train a modern-generator branch on OpenFakeTiny and evaluate it on "
            "the generator-disjoint core_test split and Reddit OOD."
        ),
        "protocol": {
            "data_id": "openfake-tiny-core",
            "source_cache": str(args.openfake),
            "source_cache_sha256": sha256_file(args.openfake),
            "feature_mode": args.features,
            "fit_pool": "core_train + core_validation",
            "fit_cal_split": "label x family stratified 80/20",
            "cal_fraction": args.cal_fraction,
            "c_selection": "5-fold stratified CV on fit only",
            "c_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
            "threshold": "0.99 quantile of calibration real raw scores",
            "temperature": "NLL temperature scaling on calibration split",
            "test": "core_test, generator-disjoint",
            "reddit": "reddit_test, external distribution",
            "test_used_for_selection": False,
            "seed": args.seed,
        },
        "split_sizes": {
            "fit": int(fit_index.size),
            "calibration": int(cal_index.size),
            "core_test": int(test_y.size),
            "reddit": int(reddit_y.size),
        },
        "selected_c": selected_c,
        "cv": cv_rows,
        "temperature": temperature,
        "threshold": {
            "raw": raw_threshold,
            "calibrated": calibrated_threshold,
        },
        "core_test": test_metrics,
        "core_test_per_family": test_per_family,
        "core_test_subsets": test_subsets,
        "reddit": reddit_metrics,
        "reddit_per_family": reddit_per_family,
        "reddit_subsets": reddit_subsets,
        "artifact": {
            "path": str(args.model_out),
            "sha256": sha256_file(args.model_out),
            "model_version": version,
        },
        "claim_boundary": [
            "core_test is generator-disjoint from fit; Reddit is a separate real-world OOD set.",
            "Gains are concentrated in generator families represented in fit; the new-family subset is reported separately.",
            "This branch is not a universal detector and must be routed by a domain gate.",
            "The source feature cache is derived from OpenFakeTiny; raw images are not redistributed.",
        ],
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
