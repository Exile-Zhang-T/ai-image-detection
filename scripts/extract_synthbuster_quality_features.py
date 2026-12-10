"""Stream the Synthbuster+ test split and retain compact reliability features."""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from pyarrow.parquet import ParquetFile
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.moe.quality import compute_quality_features  # noqa: E402
from external_validation import FrozenBatchExtractor  # noqa: E402


DATASET_ID = "marco-willi/synthbuster-plus"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/synthbuster_quality_features.npz",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = sorted(HfApi().list_repo_files(DATASET_ID, repo_type="dataset"))
    shards = [name for name in files if name.startswith("data/test-")]
    if not shards:
        raise RuntimeError("Synthbuster+ has no test shards")

    extractor = FrozenBatchExtractor(
        {},
        device="auto",
        allow_download=False,
    )
    quality = []
    clip_features = []
    dino_means = []
    dino_stds = []
    labels = []
    image_ids = []
    ds_names = []
    sources = []
    with tempfile.TemporaryDirectory(
        dir=args.cache_dir,
        prefix="synthbuster-quality-",
    ) as cache_dir:
        progress = tqdm(desc="Synthbuster+ test", unit="image")
        for shard in shards:
            path = Path(
                hf_hub_download(
                    DATASET_ID,
                    shard,
                    repo_type="dataset",
                    cache_dir=cache_dir,
                )
            )
            parquet = ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=args.batch_size):
                images = []
                metadata = []
                for row in batch.to_pylist():
                    image_value = row["image"]
                    image_bytes = (
                        image_value["bytes"]
                        if isinstance(image_value, dict)
                        else image_value
                    )
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        images.append(image.convert("RGB"))
                    metadata.append(row)
                clip_batch, dino_batch, dino_std_batch = (
                    extractor.extract_feature_bundle(images)
                )
                for image, row, clip_value, dino_mean, dino_std in zip(
                    images,
                    metadata,
                    clip_batch,
                    dino_batch,
                    dino_std_batch,
                    strict=True,
                ):
                    quality.append(compute_quality_features(image))
                    clip_features.append(clip_value)
                    dino_means.append(dino_mean)
                    dino_stds.append(dino_std)
                    labels.append(1 if int(row["label"]) == 1 else 0)
                    image_ids.append(str(row["image_id"]))
                    ds_names.append(str(row["ds_name"]))
                    sources.append(str(row["source"]))
                    progress.update(1)
        progress.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(quality, dtype=np.float32),
        clip_l10=np.asarray(clip_features, dtype=np.float32),
        feature_names=np.asarray(
            [
                "high_frequency_energy",
                "blur_score",
                "jpeg_blockiness_score",
            ]
        ),
        dino_patch_mean=np.asarray(dino_means, dtype=np.float32),
        dino_patch_std=np.asarray(dino_stds, dtype=np.float32),
        label_ai=np.asarray(labels, dtype=np.int64),
        image_id=np.asarray(image_ids),
        ds_name=np.asarray(ds_names),
        source=np.asarray(sources),
    )
    print(f"wrote {args.out} rows={len(labels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
