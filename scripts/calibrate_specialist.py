#!/usr/bin/env python3
"""Fit a temperature for the 32x32 specialist on its held-out CIFAKE calibration split.

The specialist probe was trained on the 70% train + 15% dev portion. The
remaining 15% calibration split was used only for the raw threshold, not for
probe weights. This script re-extracts that split and fits a single temperature
for the fused score; the CIFAKE test split is never used.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.inference import branch_probabilities, load_model_bundle  # noqa: E402
from external_validation import FrozenBatchExtractor  # noqa: E402

TRAIN_PATH = REPO / "data/external/CIFAKE/train-00000-of-00001.parquet"
SPECIALIST = REPO / "artifacts/models/cifake32_clipdino_specialist_v1.npz"
OUTPUT = REPO / "experiments/system/specialist_calibration.json"
SEED = 20261124


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cal", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import pyarrow.parquet as pq

    table = pq.read_table(TRAIN_PATH, columns=["label"])
    y_all = np.asarray([1 if int(v) == 0 else 0 for v in table["label"].to_pylist()], dtype=np.int64)
    train_index, remaining_index = train_test_split(
        np.arange(y_all.size), test_size=0.30, random_state=SEED, stratify=y_all
    )
    _, cal_index = train_test_split(
        remaining_index, test_size=0.50, random_state=SEED, stratify=y_all[remaining_index]
    )
    cal_index = np.sort(cal_index)
    if args.max_cal and args.max_cal < cal_index.size:
        rng = np.random.default_rng(SEED)
        cal_index = np.sort(rng.choice(cal_index, size=args.max_cal, replace=False))
    cal_set = set(int(i) for i in cal_index)
    print(f"cal rows: {len(cal_set)} of {y_all.size}", flush=True)

    images: list[Image.Image] = []
    labels: list[int] = []
    for batch in pq.ParquetFile(TRAIN_PATH).iter_batches(batch_size=args.batch_size):
        rows = batch.to_pylist()
        for row in rows:
            # row index is not in the batch; use a running counter
            pass
        break
    # Re-read with a running index; the loop above only validates the schema.
    images.clear(); labels.clear()
    idx = 0
    pending_images: list[Image.Image] = []
    pending_labels: list[int] = []
    base = load_model_bundle(REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz")
    extractor = FrozenBatchExtractor(base, device=args.device, allow_download=False)
    clip_parts, dino_parts = [], []
    for batch in pq.ParquetFile(TRAIN_PATH).iter_batches(batch_size=args.batch_size):
        rows = batch.to_pylist()
        for row in rows:
            if idx in cal_set:
                cell = row["image"]
                data = cell.get("bytes") if isinstance(cell, dict) else None
                if data is None:
                    raise ValueError("missing image bytes")
                with Image.open(io.BytesIO(data)) as image:
                    pending_images.append(image.convert("RGB"))
                pending_labels.append(int(y_all[idx]))
                if len(pending_images) >= args.batch_size:
                    c, d = extractor.extract_features(pending_images)
                    clip_parts.append(c.astype(np.float32)); dino_parts.append(d.astype(np.float32))
                    labels.extend(pending_labels)
                    pending_images.clear(); pending_labels.clear()
            idx += 1
        print(f"scanned {idx:,}/{y_all.size:,}, cal {len(labels):,}", flush=True)
    if pending_images:
        c, d = extractor.extract_features(pending_images)
        clip_parts.append(c.astype(np.float32)); dino_parts.append(d.astype(np.float32))
        labels.extend(pending_labels)
    clip = np.concatenate(clip_parts); dino = np.concatenate(dino_parts)
    y = np.asarray(labels, dtype=np.int64)
    print(f"extracted {len(y)} rows", flush=True)

    with np.load(SPECIALIST, allow_pickle=False) as z:
        bundle = {k: np.asarray(z[k]) for k in z.files}
    p_clip, p_dino = branch_probabilities(bundle, clip_features=clip, dino_features=dino)
    scores = 0.5 * (p_clip + p_dino)
    threshold = float(np.asarray(bundle["threshold"]).reshape(()))
    raw_p = sigmoid(logit(scores))
    before = {"nll": float(log_loss(y, raw_p, labels=[0, 1])), "ece": ece(y, raw_p)}
    raw_pred = scores > threshold
    before["accuracy"] = float(np.mean(raw_pred == y))
    before["tpr"] = float(raw_pred[y == 1].mean())
    before["fpr"] = float(raw_pred[y == 0].mean())

    def objective(t: float) -> float:
        return float(log_loss(y, sigmoid(logit(scores) / t), labels=[0, 1]))

    result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
    temperature = float(result.x)
    calibrated = sigmoid(logit(scores) / temperature)
    after = {"nll": float(log_loss(y, calibrated, labels=[0, 1])), "ece": ece(y, calibrated)}
    calibrated_threshold = float(sigmoid(np.asarray(logit(np.asarray(threshold))) / temperature))
    after["threshold_calibrated"] = calibrated_threshold
    after["accuracy"] = float(np.mean((calibrated > calibrated_threshold) == y))
    after["tpr"] = float((calibrated > calibrated_threshold)[y == 1].mean())
    after["fpr"] = float((calibrated > calibrated_threshold)[y == 0].mean())

    report = {
        "schema_version": 1,
        "purpose": "Temperature calibration for the CIFAKE 32x32 specialist fusion score on the held-out calibration split.",
        "protocol": {
            "train_path": str(TRAIN_PATH),
            "split": "70% train / 15% dev / 15% calibration; seed 20261124; test never used",
            "calibration_rows": int(y.size),
            "max_cal": args.max_cal,
            "branch": "fusion of CLIP and DINO specialist probes",
            "raw_threshold": threshold,
        },
        "before": before,
        "temperature": temperature,
        "after": after,
        "claim_boundary": [
            "This calibrates only the 32x32 specialist; legacy/modern calibration is unchanged.",
            "The test split was not used for temperature fitting.",
            "CIFAKE is a 32x32 domain; this does not imply low-resolution generalization.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
