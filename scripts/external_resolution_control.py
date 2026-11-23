#!/usr/bin/env python3
"""Compare the frozen detector on native images and the same images at 32x32.

This is an in-domain diagnostic control for the CIFAKE external test. It uses
the same real and generated image seeds at both resolutions, keeps the frozen
threshold, and therefore isolates the sensitivity of the deployed pipeline to
the 32-pixel input regime.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.inference import load_model_bundle  # noqa: E402
from external_validation import (  # noqa: E402
    FrozenBatchExtractor,
    detection_metrics,
)


DATA = REPO / "data" / "raw"
SOURCES = {
    "real": (DATA / "ImageNet_val/validation-00000-of-00015.parquet", 0),
    "biggan": (DATA / "GenImage_BigGAN/train-00000-of-00008.parquet", 1),
    "adm": (DATA / "GenImage_ADM/train-00000-of-00046.parquet", 1),
    "glide": (DATA / "GenImage_glide/train-00000-of-00021.parquet", 1),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "experiments/external/resolution_control.json",
    )
    return parser.parse_args()


def load_images(source: str, limit: int) -> list[Image.Image]:
    path, label = SOURCES[source]
    images: list[Image.Image] = []
    for sample in iter_parquet(
        str(path),
        source=source,
        label=label,
        limit=limit,
        batch_size=64,
    ):
        images.append(sample.image.convert("RGB"))
    if len(images) != limit:
        raise RuntimeError(
            f"{source}: requested {limit} decodable images, found {len(images)}"
        )
    return images


def resized_jpeg32(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def predict_images(
    extractor: FrozenBatchExtractor,
    images: list[Image.Image],
    batch_size: int,
) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {"clip": [], "dino": [], "fusion": []}
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        predicted = extractor.predict(batch)
        for name in chunks:
            chunks[name].append(predicted[name])
    return {name: np.concatenate(values) for name, values in chunks.items()}


def main() -> None:
    args = parse_args()
    if args.samples_per_class <= 0:
        raise ValueError("--samples-per-class must be positive")

    bundle = load_model_bundle(
        REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz"
    )
    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    extractor = FrozenBatchExtractor(
        bundle, device=args.device, allow_download=False
    )
    started = time.perf_counter()
    print(f"Loading {args.samples_per_class} real images")
    real_images = load_images("real", args.samples_per_class)
    real_conditions = {
        "native": real_images,
        "jpeg32": [resized_jpeg32(image) for image in real_images],
    }

    result: dict[str, object] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "in-domain resolution control for the independent CIFAKE stress test"
        ),
        "protocol": {
            "model_version": str(
                np.asarray(bundle["model_version"]).reshape(())
            ),
            "threshold": threshold,
            "decision": "model_score > threshold",
            "samples_per_class": args.samples_per_class,
            "bootstrap_draws": args.bootstrap,
            "bootstrap_seed": args.seed,
            "native_condition": "original RGB image",
            "jpeg32_condition": (
                "same image resized to 32x32 with Lanczos, JPEG quality 90"
            ),
            "data_role": (
                "in-domain diagnostic only; not an external-generalisation claim"
            ),
        },
        "sources": {},
    }

    for source in ("biggan", "adm", "glide"):
        print(f"Loading {args.samples_per_class} fake images from {source}")
        fake_images = load_images(source, args.samples_per_class)
        result["sources"][source] = {"conditions": {}}
        for condition in ("native", "jpeg32"):
            print(f"  predicting {condition}")
            fake_condition = (
                fake_images
                if condition == "native"
                else [resized_jpeg32(image) for image in fake_images]
            )
            all_images = real_conditions[condition] + fake_condition
            scores = predict_images(extractor, all_images, args.batch_size)
            y_fake = np.r_[
                np.zeros(args.samples_per_class, dtype=np.int64),
                np.ones(args.samples_per_class, dtype=np.int64),
            ]
            metrics = {
                name: detection_metrics(
                    y_fake,
                    branch_scores,
                    threshold,
                    bootstrap=args.bootstrap,
                    seed=args.seed,
                )
                for name, branch_scores in scores.items()
            }
            result["sources"][source]["conditions"][condition] = metrics

    for source in result["sources"]:
        native = result["sources"][source]["conditions"]["native"]["fusion"]
        lowres = result["sources"][source]["conditions"]["jpeg32"]["fusion"]
        result["sources"][source]["fusion_native_minus_jpeg32"] = {
            "auroc_delta": native["auroc"] - lowres["auroc"],
            "tpr_at_fpr_1pct_delta": (
                native["tpr_at_fpr_1pct"] - lowres["tpr_at_fpr_1pct"]
            ),
        }

    result["runtime_seconds"] = time.perf_counter() - started
    result["device"] = extractor.device
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                source: {
                    condition: payload["fusion"]["auroc"]
                    for condition, payload in values["conditions"].items()
                }
                for source, values in result["sources"].items()
            },
            indent=2,
        )
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
