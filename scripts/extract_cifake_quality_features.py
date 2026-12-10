"""Extract quality features and DINOv2 mean tokens for CIFAKE."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pyarrow import parquet as pq
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.moe.quality import compute_quality_features  # noqa: E402
from external_validation import FrozenBatchExtractor  # noqa: E402


DEFAULT_ROOT = Path(
    "/Users/zhangjintong/HKUST/ai-image-detection/data/external/CIFAKE"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/cifake_test_quality_features.npz",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def _training_hashes(path: Path, batch_size: int) -> set[str]:
    hashes: set[str] = set()
    parquet = pq.ParquetFile(path)
    progress = tqdm(total=parquet.metadata.num_rows, desc="train hashes")
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["image"]):
        for row in batch.to_pylist():
            image_bytes = row["image"]["bytes"]
            hashes.add(hashlib.sha256(image_bytes).hexdigest())
        progress.update(batch.num_rows)
    progress.close()
    return hashes


def main() -> int:
    args = parse_args()
    train_path = args.root / "train-00000-of-00001.parquet"
    test_path = args.root / "test-00000-of-00001.parquet"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError("CIFAKE train/test parquet files are required")

    train_hashes = _training_hashes(train_path, args.batch_size)
    extractor = FrozenBatchExtractor(
        {},
        device="auto",
        allow_download=False,
    )
    clip_features = []
    dino_stds = []
    features = []
    dino_means = []
    labels = []
    image_hashes = []
    clean_flags = []
    parquet = pq.ParquetFile(test_path)
    progress = tqdm(total=parquet.metadata.num_rows, desc="CIFAKE test")
    for batch in parquet.iter_batches(batch_size=args.batch_size):
        images = []
        metadata = []
        for row in batch.to_pylist():
            image_bytes = row["image"]["bytes"]
            with Image.open(io.BytesIO(image_bytes)) as image:
                images.append(image.convert("RGB"))
            metadata.append(
                (
                    1 if int(row["label"]) == 0 else 0,
                    hashlib.sha256(image_bytes).hexdigest(),
                )
            )
        clip_batch, dino_batch, dino_std_batch = extractor.extract_feature_bundle(
            images,
        )
        for image, (label, digest), clip_value, dino_mean, dino_std in zip(
            images,
            metadata,
            clip_batch,
            dino_batch,
            dino_std_batch,
            strict=True,
        ):
            features.append(compute_quality_features(image))
            clip_features.append(clip_value)
            dino_means.append(dino_mean)
            dino_stds.append(dino_std)
            labels.append(label)
            image_hashes.append(digest)
            clean_flags.append(digest not in train_hashes)
        progress.update(batch.num_rows)
    progress.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(features, dtype=np.float32),
        feature_names=np.asarray(
            [
                "high_frequency_energy",
                "blur_score",
                "jpeg_blockiness_score",
            ]
        ),
        clip_l10=np.asarray(clip_features, dtype=np.float32),
        dino_patch_mean=np.asarray(dino_means, dtype=np.float32),
        dino_patch_std=np.asarray(dino_stds, dtype=np.float32),
        label_ai=np.asarray(labels, dtype=np.int64),
        image_sha256=np.asarray(image_hashes),
        clean_test=np.asarray(clean_flags, dtype=bool),
    )
    print(
        f"wrote {args.out}; rows={len(labels)}; "
        f"duplicates={int(np.sum(~np.asarray(clean_flags)))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
