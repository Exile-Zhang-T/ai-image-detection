#!/usr/bin/env python3
"""Evaluate the frozen detector on independent public image-detection data.

This script reads the official test split from the local parquet snapshot,
extracts the frozen CLIP and DINO features in batches, and reports both the
deployment fusion and its two branches. It never fits a probe or selects a
threshold on the external data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.eval.metrics import tpr_at_fpr  # noqa: E402
from aidetect.inference import (  # noqa: E402
    branch_probabilities,
    late_fusion_score,
    load_model_bundle,
)
from aidetect.model_runner import canonicalize_for_clip  # noqa: E402


DATASETS = {
    "cifake": {
        "repo_id": "dragonintelligence/CIFAKE-image-dataset",
        "revision": "6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31",
        "split": "test",
        "license": None,
        "expected_rows": 20_000,
        "label_semantics": {"0": "fake", "1": "real"},
    },
    "synthbuster": {
        "repo_id": "marco-willi/synthbuster-plus",
        "revision": "dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5",
        "split": "test",
        "license": None,
        "expected_rows": 2_800,
        "label_semantics": {"0": "real", "1": "fake"},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument(
        "--parquet",
        action="append",
        required=True,
        help="Parquet path or glob; repeat for multiple files.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--square-size",
        type=int,
        help=(
            "Optional control: center-crop and resize every input to this "
            "square size before the frozen model."
        ),
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Stratified bootstrap draws for AUROC and TPR@1%% FPR intervals.",
    )
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional smoke-test row limit. Results opt into partial=true.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face backbone downloads; offline by default.",
    )
    return parser.parse_args()


def expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern))
        if not matches:
            candidate = Path(pattern)
            if candidate.is_file():
                matches = [candidate]
        paths.extend(matches)
    unique = sorted({path.resolve() for path in paths})
    if not unique:
        raise FileNotFoundError(f"no parquet files matched: {list(patterns)}")
    return unique


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [float(centre - radius), float(centre + radius)]


def percentile_interval(values: Sequence[float]) -> list[float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    low, high = np.percentile(finite, [2.5, 97.5])
    return [float(low), float(high)]


def stratified_bootstrap_intervals(
    y_fake: np.ndarray,
    scores: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, list[float]]:
    if draws <= 0:
        return {
            "auroc": [float("nan"), float("nan")],
            "tpr_at_fpr_1pct": [float("nan"), float("nan")],
        }
    real_indices = np.flatnonzero(y_fake == 0)
    fake_indices = np.flatnonzero(y_fake == 1)
    rng = np.random.default_rng(seed)
    auc_values: list[float] = []
    tpr_values: list[float] = []
    for _ in range(draws):
        sampled = np.concatenate(
            [
                rng.choice(real_indices, size=real_indices.size, replace=True),
                rng.choice(fake_indices, size=fake_indices.size, replace=True),
            ]
        )
        sampled_y = y_fake[sampled]
        sampled_scores = scores[sampled]
        auc_values.append(float(roc_auc_score(sampled_y, sampled_scores)))
        tpr_values.append(
            float(tpr_at_fpr(sampled_y, sampled_scores, target_fpr=0.01))
        )
    return {
        "auroc": percentile_interval(auc_values),
        "tpr_at_fpr_1pct": percentile_interval(tpr_values),
    }


def detection_metrics(
    y_fake: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    predicted_fake = scores > threshold
    true_positive = int(np.sum(predicted_fake & (y_fake == 1)))
    false_positive = int(np.sum(predicted_fake & (y_fake == 0)))
    false_negative = int(np.sum(~predicted_fake & (y_fake == 1)))
    true_negative = int(np.sum(~predicted_fake & (y_fake == 0)))
    n_fake = true_positive + false_negative
    n_real = false_positive + true_negative
    tpr = true_positive / n_fake
    fpr = false_positive / n_real
    intervals = stratified_bootstrap_intervals(y_fake, scores, bootstrap, seed)
    return {
        "auroc": float(roc_auc_score(y_fake, scores)),
        "auroc_ci_95_bootstrap": intervals["auroc"],
        "tpr_at_fpr_1pct": float(tpr_at_fpr(y_fake, scores, target_fpr=0.01)),
        "tpr_at_fpr_1pct_ci_95_bootstrap": intervals["tpr_at_fpr_1pct"],
        "fixed_threshold": threshold,
        "fixed_threshold_confusion": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
        "fixed_threshold_tpr": tpr,
        "fixed_threshold_tpr_ci_95_wilson": wilson_interval(
            true_positive, n_fake
        ),
        "fixed_threshold_fpr": fpr,
        "fixed_threshold_fpr_ci_95_wilson": wilson_interval(
            false_positive, n_real
        ),
        "fixed_threshold_balanced_accuracy": 0.5 * (tpr + (1.0 - fpr)),
        "fixed_threshold_accuracy": float(np.mean(predicted_fake == (y_fake == 1))),
        "score_median_real": float(np.median(scores[y_fake == 0])),
        "score_median_fake": float(np.median(scores[y_fake == 1])),
    }


def rate_row(
    mask: np.ndarray,
    predicted_fake: np.ndarray,
    expected_fake: bool,
) -> dict[str, Any]:
    selected = predicted_fake[mask]
    successes = int(np.sum(selected))
    total = int(mask.sum())
    return {
        "n": total,
        "rate": successes / total if total else float("nan"),
        "successes": successes,
        "wilson_ci_95": wilson_interval(successes, total),
        "interpretation": "TPR" if expected_fake else "FPR",
    }


def grouped_metrics(
    y_fake: np.ndarray,
    scores_by_system: dict[str, np.ndarray],
    sources: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for source in sorted(set(sources.tolist())):
        source_mask = sources == source
        source_labels = y_fake[source_mask]
        expected_fake = bool(source_labels[0] == 1)
        if not np.all(source_labels == source_labels[0]):
            raise ValueError(f"source {source!r} mixes real and fake rows")
        result[source] = {}
        for name, scores in scores_by_system.items():
            predicted_fake = scores[source_mask] > threshold
            row = rate_row(
                np.ones(source_mask.sum(), dtype=bool),
                predicted_fake,
                expected_fake=expected_fake,
            )
            row["score_median"] = float(np.median(scores[source_mask]))
            result[source][name] = row
    return result


def paired_content_control(
    y_fake: np.ndarray,
    sources: np.ndarray,
    image_ids: np.ndarray,
    scores_by_system: dict[str, np.ndarray],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compare fakes against same-content real images.

    Synthbuster+ uses each of 200 real image IDs across its generator sources.
    This control removes the global real/fake content split: within each matched
    pair, a value above 0.5 means the fake received the larger score.
    """
    result: dict[str, dict[str, Any]] = {}
    for source in sorted(set(sources[y_fake == 1].tolist())):
        source_mask = sources == source
        fake_mask = source_mask & (y_fake == 1)
        source_ids = image_ids[fake_mask]
        result[source] = {}
        for name, scores in scores_by_system.items():
            real_by_id = {
                image_id: float(score)
                for image_id, label, score in zip(
                    image_ids, y_fake, scores, strict=True
                )
                if label == 0
            }
            fake_by_id = {
                image_id: float(score)
                for image_id, score in zip(source_ids, scores[fake_mask], strict=True)
            }
            common_ids = sorted(set(real_by_id).intersection(fake_by_id))
            deltas = np.asarray(
                [fake_by_id[item] - real_by_id[item] for item in common_ids],
                dtype=np.float64,
            )
            wins = float(np.mean(deltas > 0.0) + 0.5 * np.mean(deltas == 0.0))
            count = int(deltas.size)
            successes = int(np.sum(deltas > 0.0))
            half_ties = int(np.sum(deltas == 0.0))
            result[source][name] = {
                "paired_n": count,
                "paired_fake_wins": wins,
                "ties": half_ties,
                "wilson_ci_95_ties_as_half": wilson_interval(
                    2 * successes + half_ties, 2 * count
                ),
            }
    return result


def summarize_audit(
    formats: Counter[str],
    modes: Counter[str],
    sizes: Counter[tuple[int, int]],
    corrupt_rows: int,
) -> dict[str, Any]:
    common_sizes = [
        {"width": size[0], "height": size[1], "count": count}
        for size, count in sizes.most_common(12)
    ]
    return {
        "decoded_rows": sum(formats.values()),
        "corrupt_rows": corrupt_rows,
        "formats": dict(formats),
        "source_modes": dict(modes),
        "unique_original_sizes": len(sizes),
        "most_common_original_sizes": common_sizes,
    }


class FrozenBatchExtractor:
    def __init__(
        self,
        bundle: dict[str, np.ndarray],
        *,
        device: str,
        allow_download: bool,
    ) -> None:
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModel,
            CLIPImageProcessor,
            CLIPVisionModelWithProjection,
        )

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.bundle = bundle
        local_only = not allow_download
        self.clip_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-base-patch32", local_files_only=local_only
        )
        self.clip_model = (
            CLIPVisionModelWithProjection.from_pretrained(
                "openai/clip-vit-base-patch32", local_files_only=local_only
            )
            .to(device)
            .eval()
        )
        self.dino_processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov2-small", local_files_only=local_only
        )
        self.dino_model = (
            AutoModel.from_pretrained(
                "facebook/dinov2-small", local_files_only=local_only
            )
            .to(device)
            .eval()
        )

    def extract_features(
        self, images: Sequence[Image.Image]
    ) -> tuple[np.ndarray, np.ndarray]:
        clip_features, dino_mean, _ = self.extract_feature_bundle(images)
        return clip_features, dino_mean

    def extract_feature_bundle(
        self, images: Sequence[Image.Image]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        clip_images = [canonicalize_for_clip(image) for image in images]
        clip_inputs = self.clip_processor(images=clip_images, return_tensors="pt")
        dino_inputs = self.dino_processor(images=list(images), return_tensors="pt")
        clip_inputs = {
            key: value.to(self.device) for key, value in clip_inputs.items()
        }
        dino_inputs = {
            key: value.to(self.device) for key, value in dino_inputs.items()
        }
        with torch.inference_mode():
            clip_output = self.clip_model(
                **clip_inputs, output_hidden_states=True
            )
            dino_output = self.dino_model(**dino_inputs)
        clip_features = clip_output.hidden_states[10][:, 0].cpu().numpy()
        dino_tokens = dino_output.last_hidden_state[:, 1:]
        dino_mean = dino_tokens.mean(dim=1).cpu().numpy()
        dino_std = dino_tokens.std(dim=1, unbiased=False).cpu().numpy()
        return clip_features, dino_mean, dino_std

    def predict(self, images: Sequence[Image.Image]) -> dict[str, np.ndarray]:
        clip_features, dino_features = self.extract_features(images)
        p_clip, p_dino = branch_probabilities(
            self.bundle,
            clip_features=clip_features,
            dino_features=dino_features,
        )
        return {
            "clip": p_clip,
            "dino": p_dino,
            "fusion": late_fusion_score(
                self.bundle,
                clip_features=clip_features,
                dino_features=dino_features,
            ),
        }


def decode_row(
    row: dict[str, Any],
    dataset_name: str,
) -> tuple[
    Image.Image,
    int,
    str,
    str | None,
    str,
    str,
    tuple[int, int],
]:
    image_record = row["image"]
    image_bytes = image_record.get("bytes")
    if image_bytes is None:
        raise ValueError("parquet row has no embedded image bytes")
    with Image.open(io.BytesIO(image_bytes)) as image:
        image_format = image.format or "UNKNOWN"
        image_mode = image.mode
        image_size = image.size
        rgb = image.convert("RGB")
    raw_label = int(row["label"])
    if dataset_name == "cifake":
        y_fake = 1 if raw_label == 0 else 0
        source = "CIFAKE/FAKE" if y_fake else "CIFAKE/REAL"
        image_id = image_record.get("path")
    else:
        y_fake = raw_label
        source = str(row["source"])
        image_id = str(row["image_id"])
    return rgb, y_fake, source, image_id, image_format, image_mode, image_size


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.square_size is not None and args.square_size <= 0:
        raise ValueError("--square-size must be positive")
    files = expand_paths(args.parquet)
    if not args.allow_download:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    bundle = load_model_bundle(args.bundle)
    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    extractor = FrozenBatchExtractor(
        bundle,
        device=args.device,
        allow_download=args.allow_download,
    )

    labels: list[int] = []
    sources: list[str] = []
    image_ids: list[str | None] = []
    row_formats: list[str] = []
    row_modes: list[str] = []
    row_sizes: list[tuple[int, int]] = []
    scores = {"clip": [], "dino": [], "fusion": []}
    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    sizes: Counter[tuple[int, int]] = Counter()
    corrupt_rows = 0
    seen_rows = 0
    batch_count = 0
    started = time.perf_counter()

    print(f"Evaluating {DATASETS[args.dataset]['repo_id']} on {extractor.device}")
    print(f"Files: {len(files)}; frozen threshold: {threshold:.16f}")
    for file_index, path in enumerate(files, start=1):
        parquet = pq.ParquetFile(path)
        print(f"[{file_index}/{len(files)}] {path.name}: {parquet.metadata.num_rows} rows")
        for batch in parquet.iter_batches(batch_size=args.batch_size):
            batch_count += 1
            rows = batch.to_pylist()
            batch_images: list[Image.Image] = []
            batch_metadata: list[tuple[int, str, str | None]] = []
            for row in rows:
                if args.limit is not None and seen_rows >= args.limit:
                    break
                seen_rows += 1
                try:
                    (
                        image,
                        y_fake,
                        source,
                        image_id,
                        image_format,
                        image_mode,
                        image_size,
                    ) = decode_row(row, args.dataset)
                except Exception:
                    corrupt_rows += 1
                    continue
                if args.square_size is not None:
                    image = ImageOps.fit(
                        image,
                        (args.square_size, args.square_size),
                        method=Image.Resampling.LANCZOS,
                    ).convert("RGB")
                batch_images.append(image)
                batch_metadata.append((y_fake, source, image_id))
                row_formats.append(image_format)
                row_modes.append(image_mode)
                row_sizes.append(image_size)
                formats[image_format] += 1
                modes[image_mode] += 1
                sizes[image_size] += 1
            if batch_images:
                predicted = extractor.predict(batch_images)
                for name in scores:
                    scores[name].extend(float(value) for value in predicted[name])
                labels.extend(item[0] for item in batch_metadata)
                sources.extend(item[1] for item in batch_metadata)
                image_ids.extend(item[2] for item in batch_metadata)
            if batch_count == 1 or batch_count % 20 == 0:
                print(
                    f"  processed {len(labels):,}/"
                    f"{args.limit or DATASETS[args.dataset]['expected_rows']:,}"
                )
            if args.limit is not None and seen_rows >= args.limit:
                break
        if args.limit is not None and seen_rows >= args.limit:
            break

    elapsed = time.perf_counter() - started
    y_fake = np.asarray(labels, dtype=np.int64)
    source_array = np.asarray(sources, dtype=object)
    image_id_array = np.asarray(image_ids, dtype=object)
    format_array = np.asarray(row_formats, dtype=object)
    mode_array = np.asarray(row_modes, dtype=object)
    size_array = np.asarray(row_sizes, dtype=object)
    scores = {name: np.asarray(values, dtype=np.float64) for name, values in scores.items()}
    if y_fake.size == 0 or set(y_fake.tolist()) != {0, 1}:
        raise RuntimeError("external evaluation requires decoded rows from both classes")

    per_system = {
        name: detection_metrics(
            y_fake,
            values,
            threshold,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        for name, values in scores.items()
    }
    grouped = grouped_metrics(y_fake, scores, source_array, threshold)
    paired_control = None
    if args.dataset == "synthbuster":
        paired_control = paired_content_control(
            y_fake, source_array, image_id_array, scores
        )
        source_tprs = [
            grouped[source]["fusion"]["rate"]
            for source in grouped
            if grouped[source]["fusion"]["interpretation"] == "TPR"
        ]
    else:
        source_tprs = []

    dataset_spec = DATASETS[args.dataset]
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "partial": args.limit is not None,
        "dataset": {
            **dataset_spec,
            "files": [
                {
                    "path": str(path.relative_to(REPO))
                    if path.is_relative_to(REPO)
                    else str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in files
            ],
        },
        "protocol": {
            "model_version": str(
                np.asarray(bundle["model_version"]).reshape(())
            ),
            "bundle_sha256": sha256(args.bundle),
            "threshold": threshold,
            "decision": "model_score > threshold",
            "refit_on_external_data": False,
            "threshold_selected_on_external_data": False,
            "device": extractor.device,
            "batch_size": args.batch_size,
            "input_transform": (
                {
                    "type": "center_crop_and_resize",
                    "size": [args.square_size, args.square_size],
                    "resampling": "lanczos",
                }
                if args.square_size is not None
                else {"type": "none"}
            ),
            "bootstrap_draws": args.bootstrap,
            "bootstrap_seed": args.seed,
            "repository_git_revision": get_git_revision(),
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "seconds": elapsed,
                "rows_per_second": len(labels) / elapsed,
            },
        },
        "audit": {
            "rows_read": seen_rows,
            "rows_evaluated": int(y_fake.size),
            "label_counts": {
                "real": int(np.sum(y_fake == 0)),
                "fake": int(np.sum(y_fake == 1)),
            },
            **summarize_audit(formats, modes, sizes, corrupt_rows),
            "by_label": {
                label_name: summarize_audit(
                    Counter(format_array[label_mask].tolist()),
                    Counter(mode_array[label_mask].tolist()),
                    Counter(tuple(size) for size in size_array[label_mask]),
                    0,
                )
                for label_name, label_mask in (
                    ("real", y_fake == 0),
                    ("fake", y_fake == 1),
                )
            },
        },
        "metrics_by_system": per_system,
        "metrics_by_source": grouped,
        "source_macro_fake_tpr": (
            {
                "n_sources": len(source_tprs),
                "mean": float(np.mean(source_tprs)),
                "std": float(np.std(source_tprs, ddof=1)),
                "min": float(np.min(source_tprs)),
                "max": float(np.max(source_tprs)),
            }
            if source_tprs
            else None
        ),
        "paired_same_content_control": paired_control,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(per_system, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
