#!/usr/bin/env python3
"""Train a 32x32 specialist on the official CIFAKE train split.

The untouched CIFAKE test split is used only after model selection and
threshold calibration. The result tests a concrete intervention for the
observed low-resolution failure: train a dedicated branch when the router
detects small inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.eval.metrics import tpr_at_fpr  # noqa: E402
from aidetect.inference import branch_probabilities, load_model_bundle  # noqa: E402
from external_validation import FrozenBatchExtractor, detection_metrics  # noqa: E402


TRAIN_PATH = REPO / "data/external/CIFAKE/train-00000-of-00001.parquet"
TEST_PATH = REPO / "data/external/CIFAKE/test-00000-of-00001.parquet"
BASE_RESULT = REPO / "experiments/external/cifake_test.json"
CACHE_DIR = REPO / "experiments/runs"
BUNDLE_OUTPUT = REPO / "artifacts/models/cifake32_clipdino_specialist_v1.npz"
REPORT_OUTPUT = REPO / "experiments/external/cifake_specialist.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=CACHE_DIR,
        help="Temporary feature cache; safe to delete after the run.",
    )
    return parser.parse_args()


def build_extractor(device: str) -> FrozenBatchExtractor:
    base_bundle = load_model_bundle(
        REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
    )
    return FrozenBatchExtractor(
        base_bundle,
        device=device,
        allow_download=False,
    )


def extract_split(
    path: Path,
    *,
    extractor: FrozenBatchExtractor,
    batch_size: int,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"Loading cached features: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cache:
            return {name: cache[name].copy() for name in cache.files}

    clip_features: list[np.ndarray] = []
    dino_features: list[np.ndarray] = []
    labels: list[int] = []
    image_hashes: list[str] = []
    batch_count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        batch_count += 1
        images: list[Image.Image] = []
        batch_labels: list[int] = []
        batch_hashes: list[str] = []
        for row in batch.to_pylist():
            image_bytes = row["image"].get("bytes")
            if image_bytes is None:
                raise ValueError(f"missing image bytes in {path}")
            with Image.open(io.BytesIO(image_bytes)) as image:
                images.append(image.convert("RGB"))
            # The CIFAKE card defines 0=fake and 1=real.
            batch_labels.append(1 if int(row["label"]) == 0 else 0)
            batch_hashes.append(hashlib.sha256(image_bytes).hexdigest())
        clip, dino = extractor.extract_features(images)
        clip_features.append(clip.astype(np.float32))
        dino_features.append(dino.astype(np.float32))
        labels.extend(batch_labels)
        image_hashes.extend(batch_hashes)
        if batch_count == 1 or batch_count % 20 == 0:
            print(f"  extracted {len(labels):,} rows", flush=True)

    result = {
        "clip": np.concatenate(clip_features),
        "dino": np.concatenate(dino_features),
        "y_fake": np.asarray(labels, dtype=np.int8),
        "image_sha256": np.asarray(image_hashes),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **result)
    return result


def fit_probe(
    features: np.ndarray,
    y_fake: np.ndarray,
    c_value: float,
) -> dict[str, np.ndarray | float]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=3000,
        random_state=0,
    ).fit(x_scaled, y_fake)
    return {
        "mean": scaler.mean_.astype(np.float64),
        "scale": scaler.scale_.astype(np.float64),
        "coef": classifier.coef_[0].astype(np.float64),
        "intercept": float(classifier.intercept_[0]),
    }


def probe_probability(
    features: np.ndarray,
    model: dict[str, np.ndarray | float],
) -> np.ndarray:
    standardized = (
        np.asarray(features, dtype=np.float64) - model["mean"]
    ) / model["scale"]
    logits = standardized @ model["coef"] + float(model["intercept"])
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def threshold_on_real(real_scores: np.ndarray) -> float:
    return float(np.quantile(real_scores, 0.99, method="higher"))


def metric_row(
    y_fake: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predicted_fake = scores > threshold
    true_positive = int(np.sum(predicted_fake & (y_fake == 1)))
    false_positive = int(np.sum(predicted_fake & (y_fake == 0)))
    false_negative = int(np.sum(~predicted_fake & (y_fake == 1)))
    true_negative = int(np.sum(~predicted_fake & (y_fake == 0)))
    tpr = true_positive / (true_positive + false_negative)
    fpr = false_positive / (false_positive + true_negative)
    return {
        "auroc": float(roc_auc_score(y_fake, scores)),
        "tpr_at_fpr_1pct": float(tpr_at_fpr(y_fake, scores, 0.01)),
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "tpr": tpr,
        "fpr": fpr,
        "balanced_accuracy": 0.5 * (tpr + 1.0 - fpr),
    }


def evaluate_budget(
    clip_fit: np.ndarray,
    dino_fit: np.ndarray,
    y_fit: np.ndarray,
    clip_cal: np.ndarray,
    dino_cal: np.ndarray,
    y_cal: np.ndarray,
    clip_test: np.ndarray,
    dino_test: np.ndarray,
    y_test: np.ndarray,
    *,
    per_class: int,
    clip_c: float,
    dino_c: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, dict], dict[str, dict]]:
    rng = np.random.default_rng(seed + per_class)
    real_fit = np.flatnonzero(y_fit == 0)
    fake_fit = np.flatnonzero(y_fit == 1)
    if per_class > real_fit.size or per_class > fake_fit.size:
        raise ValueError("training budget exceeds the available fit indices")
    selected = np.concatenate(
        [
            rng.choice(real_fit, size=per_class, replace=False),
            rng.choice(fake_fit, size=per_class, replace=False),
        ]
    )
    rng.shuffle(selected)

    clip_model = fit_probe(clip_fit[selected], y_fit[selected], clip_c)
    dino_model = fit_probe(dino_fit[selected], y_fit[selected], dino_c)

    cal_clip = probe_probability(clip_cal, clip_model)
    cal_dino = probe_probability(dino_cal, dino_model)
    cal_fusion = 0.5 * (cal_clip + cal_dino)
    thresholds = {
        "clip": threshold_on_real(cal_clip[y_cal == 0]),
        "dino": threshold_on_real(cal_dino[y_cal == 0]),
        "fusion": threshold_on_real(cal_fusion[y_cal == 0]),
    }

    test_clip = probe_probability(clip_test, clip_model)
    test_dino = probe_probability(dino_test, dino_model)
    scores = {
        "clip": test_clip,
        "dino": test_dino,
        "fusion": 0.5 * (test_clip + test_dino),
    }
    metrics = {
        name: metric_row(y_test, values, thresholds[name])
        for name, values in scores.items()
    }
    return (
        {
            "per_class": per_class,
            "total_fit_rows": 2 * per_class,
            "metrics": metrics,
        },
        {"clip": clip_model, "dino": dino_model},
        thresholds,
    )


def choose_c(
    branch: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    candidates: list[float],
) -> tuple[float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    best: tuple[float, float] | None = None
    for c_value in candidates:
        model = fit_probe(x_fit, y_fit, c_value)
        dev_scores = probe_probability(x_dev, model)
        auc = float(roc_auc_score(y_dev, dev_scores))
        tpr1 = float(tpr_at_fpr(y_dev, dev_scores, 0.01))
        rows.append({"C": c_value, "dev_auroc": auc, "dev_tpr_at_1pct": tpr1})
        rank = (auc, tpr1)
        if best is None or rank > best:
            best = (auc, tpr1)
    assert best is not None
    selected = max(rows, key=lambda row: (row["dev_auroc"], row["dev_tpr_at_1pct"]))
    print(f"{branch} C grid: {rows}; selected C={selected['C']}")
    return float(selected["C"]), rows


def save_specialist_bundle(
    clip_model: dict[str, np.ndarray | float],
    dino_model: dict[str, np.ndarray | float],
    threshold: float,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        clip_mean=np.asarray(clip_model["mean"]),
        clip_scale=np.asarray(clip_model["scale"]),
        clip_coef=np.asarray(clip_model["coef"]),
        clip_intercept=np.asarray(clip_model["intercept"]),
        dino_mean=np.asarray(dino_model["mean"]),
        dino_scale=np.asarray(dino_model["scale"]),
        dino_coef=np.asarray(dino_model["coef"]),
        dino_intercept=np.asarray(dino_model["intercept"]),
        threshold=np.asarray(threshold),
        model_version=np.asarray("cifake32-clipdino-specialist-v1"),
        label_map=np.asarray(["real", "ai"]),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    extractor = build_extractor(args.device)
    started = time.perf_counter()
    print(f"Extracting CIFAKE train and test with device={extractor.device}")
    train = extract_split(
        TRAIN_PATH,
        extractor=extractor,
        batch_size=args.batch_size,
        cache_path=args.feature_cache_dir / "cifake_train_features.npz",
    )
    test = extract_split(
        TEST_PATH,
        extractor=extractor,
        batch_size=args.batch_size,
        cache_path=args.feature_cache_dir / "cifake_test_features.npz",
    )

    y_train = train["y_fake"].astype(np.int64)
    y_test = test["y_fake"].astype(np.int64)
    train_hashes = set(train["image_sha256"].tolist())
    duplicate_mask = np.asarray(
        [digest in train_hashes for digest in test["image_sha256"].tolist()]
    )
    clean_test_mask = ~duplicate_mask
    clean_test = {
        "clip": test["clip"][clean_test_mask],
        "dino": test["dino"][clean_test_mask],
    }
    y_test_clean = y_test[clean_test_mask]
    train_index, remaining_index = train_test_split(
        np.arange(y_train.size),
        test_size=0.30,
        random_state=args.seed,
        stratify=y_train,
    )
    dev_index, cal_index = train_test_split(
        remaining_index,
        test_size=0.50,
        random_state=args.seed,
        stratify=y_train[remaining_index],
    )
    fit_pool_index = np.concatenate([train_index, dev_index])
    fit_pool_index.sort()

    clip_c, clip_c_grid = choose_c(
        "CLIP",
        train["clip"][train_index],
        y_train[train_index],
        train["clip"][dev_index],
        y_train[dev_index],
        [0.001, 0.01, 0.1, 1.0],
    )
    dino_c, dino_c_grid = choose_c(
        "DINO",
        train["dino"][train_index],
        y_train[train_index],
        train["dino"][dev_index],
        y_train[dev_index],
        [0.001, 0.01, 0.1, 1.0],
    )

    budgets = [50, 100, 250, 500, 1000, 2500, 5000, 10_000]
    per_class_fit = int(min(np.sum(y_train[fit_pool_index] == 0), np.sum(y_train[fit_pool_index] == 1)))
    if per_class_fit not in budgets:
        budgets.append(per_class_fit)

    curve: list[dict[str, Any]] = []
    final_models: dict[str, dict] | None = None
    final_thresholds: dict[str, float] | None = None
    for budget in budgets:
        print(f"Training specialist with {budget:,} images per class")
        row, models, thresholds = evaluate_budget(
            train["clip"][fit_pool_index],
            train["dino"][fit_pool_index],
            y_train[fit_pool_index],
            train["clip"][cal_index],
            train["dino"][cal_index],
            y_train[cal_index],
            clean_test["clip"],
            clean_test["dino"],
            y_test_clean,
            per_class=budget,
            clip_c=clip_c,
            dino_c=dino_c,
            seed=args.seed,
        )
        curve.append(row)
        final_models = models
        final_thresholds = thresholds

    assert final_models is not None and final_thresholds is not None
    save_specialist_bundle(
        final_models["clip"],
        final_models["dino"],
        final_thresholds["fusion"],
        BUNDLE_OUTPUT,
    )

    base = json.loads(BASE_RESULT.read_text(encoding="utf-8"))
    base_bundle = extractor.bundle
    base_clip, base_dino = branch_probabilities(
        base_bundle,
        clip_features=clean_test["clip"],
        dino_features=clean_test["dino"],
    )
    base_threshold = float(np.asarray(base_bundle["threshold"]).reshape(()))
    base_clean_scores = {
        "clip": base_clip,
        "dino": base_dino,
        "fusion": 0.5 * (base_clip + base_dino),
    }
    base_clean_metrics = {
        name: metric_row(y_test_clean, values, base_threshold)
        for name, values in base_clean_scores.items()
    }
    final_row = curve[-1]
    final_test_clip = probe_probability(clean_test["clip"], final_models["clip"])
    final_test_dino = probe_probability(clean_test["dino"], final_models["dino"])
    final_test_scores = {
        "clip": final_test_clip,
        "dino": final_test_dino,
        "fusion": 0.5 * (final_test_clip + final_test_dino),
    }
    final_metrics_with_ci = {
        name: detection_metrics(
            y_test_clean,
            values,
            final_thresholds[name],
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        for name, values in final_test_scores.items()
    }
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Test an input-routed 32x32 specialist after diagnosing the frozen "
            "general model's low-resolution failure."
        ),
        "dataset": {
            "repo_id": "dragonintelligence/CIFAKE-image-dataset",
            "revision": "6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31",
            "train_sha256": sha256_file(TRAIN_PATH),
            "test_sha256": sha256_file(TEST_PATH),
            "train_rows": int(y_train.size),
            "test_rows": int(y_test.size),
            "train_label_counts": {
                "real": int(np.sum(y_train == 0)),
                "fake": int(np.sum(y_train == 1)),
            },
            "test_label_counts": {
                "real": int(np.sum(y_test == 0)),
                "fake": int(np.sum(y_test == 1)),
            },
            "exact_cross_split_duplicate_images": int(np.sum(duplicate_mask)),
            "exact_duplicates_by_label": {
                "real": int(np.sum(duplicate_mask & (y_test == 0))),
                "fake": int(np.sum(duplicate_mask & (y_test == 1))),
            },
            "clean_test_rows": int(np.sum(clean_test_mask)),
            "clean_test_label_counts": {
                "real": int(np.sum(y_test_clean == 0)),
                "fake": int(np.sum(y_test_clean == 1)),
            },
        },
        "protocol": {
            "seed": args.seed,
            "train_fraction": 0.70,
            "c_selection_fraction": 0.15,
            "threshold_calibration_fraction": 0.15,
            "test_used_for_selection": False,
            "test_used_for_threshold_calibration": False,
            "exact_train_test_duplicates_excluded": True,
            "selection_metric": "dev AUROC, then dev TPR at 1% FPR",
            "threshold": "99th percentile of calibration real scores",
            "clip_C_grid": clip_c_grid,
            "dino_C_grid": dino_c_grid,
            "selected_C": {"clip": clip_c, "dino": dino_c},
            "device": extractor.device,
            "batch_size": args.batch_size,
            "runtime_seconds": time.perf_counter() - started,
        },
        "published_external_result_on_unfiltered_test": {
            name: base["metrics_by_system"][name]
            for name in ("clip", "dino", "fusion")
        },
        "base_frozen_model_on_clean_test": base_clean_metrics,
        "specialist_learning_curve": curve,
        "full_specialist": final_row,
        "full_specialist_with_ci": final_metrics_with_ci,
        "improvement_on_full_train": {
            name: {
                "auroc_delta": (
                    final_row["metrics"][name]["auroc"]
                    - base_clean_metrics[name]["auroc"]
                ),
                "tpr_at_fpr_1pct_delta": (
                    final_row["metrics"][name]["tpr_at_fpr_1pct"]
                    - base_clean_metrics[name]["tpr_at_fpr_1pct"]
                ),
            }
            for name in ("clip", "dino", "fusion")
        },
        "artifact": {
            "path": str(BUNDLE_OUTPUT.relative_to(REPO)),
            "sha256": sha256_file(BUNDLE_OUTPUT),
        },
    }
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "full_specialist": final_row["metrics"],
                "improvement_on_full_train": result["improvement_on_full_train"],
                "exact_cross_split_duplicates": int(np.sum(duplicate_mask)),
                "clean_test_rows": int(np.sum(clean_test_mask)),
            },
            indent=2,
        )
    )
    print(f"Wrote {REPORT_OUTPUT}")
    print(f"Wrote {BUNDLE_OUTPUT}")


if __name__ == "__main__":
    main()
