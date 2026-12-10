"""Stream OpenFakeTiny images and persist only three quality features."""

from __future__ import annotations

import argparse
import hashlib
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


DATASET_ID = "ComplexDataLab/OpenFakeTiny"
DEFAULT_CACHE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/openfake_quality_features.npz",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--validation-cache",
        type=Path,
        default=DEFAULT_CACHE,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = sorted(HfApi().list_repo_files(DATASET_ID, repo_type="dataset"))
    groups = {
        "core_train": [name for name in files if name.startswith("core/train-")],
        "core_validation": [
            name for name in files if name.startswith("core/validation-")
        ],
        "core_test": [name for name in files if name.startswith("core/test-")],
        "reddit_test": [
            name for name in files if name.startswith("reddit/test-")
        ],
    }
    if any(not names for names in groups.values()):
        raise RuntimeError(f"missing OpenFakeTiny files: {groups}")

    features = []
    clip_features = []
    dino_means = []
    dino_stds = []
    split_values = []
    oof_split_values = []
    oof_row_indices = []
    model_values = []
    raw_labels = []
    extractor = FrozenBatchExtractor(
        {},
        device="auto",
        allow_download=False,
    )
    with tempfile.TemporaryDirectory(
        dir=args.cache_dir,
        prefix="openfake-quality-",
    ) as cache_dir:
        for split, shards in groups.items():
            progress = tqdm(desc=split, unit="image")
            split_offset = 1250 if split == "core_validation" else 0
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
                for batch in parquet.iter_batches(
                    batch_size=32,
                    columns=["image", "label", "model"],
                ):
                    images = []
                    batch_metadata = []
                    for row in batch.to_pylist():
                        image_value = row["image"]
                        image_bytes = (
                            image_value["bytes"]
                            if isinstance(image_value, dict)
                            else image_value
                        )
                        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        images.append(image)
                        batch_metadata.append(row)
                    clip_batch, dino_batch, dino_std_batch = (
                        extractor.extract_feature_bundle(images)
                    )
                    for image, row, clip_value, dino_mean, dino_std in zip(
                        images,
                        batch_metadata,
                        clip_batch,
                        dino_batch,
                        dino_std_batch,
                        strict=True,
                    ):
                        features.append(compute_quality_features(image))
                        clip_features.append(clip_value)
                        dino_means.append(dino_mean)
                        dino_stds.append(dino_std)
                        split_values.append(split)
                        if split in {"core_train", "core_validation"}:
                            oof_split_values.append(split.removeprefix("core_"))
                            oof_row_indices.append(split_offset)
                            split_offset += 1
                        else:
                            oof_split_values.append("test")
                            oof_row_indices.append(split_offset)
                            split_offset += 1
                        model_values.append(str(row["model"]))
                        raw_labels.append(str(row["label"]))
                        progress.update(1)
                print(f"finished {shard}", flush=True)
            progress.close()

    feature_array = np.asarray(features, dtype=np.float32)
    clip_array = np.asarray(clip_features, dtype=np.float32)
    dino_mean_array = np.asarray(dino_means, dtype=np.float32)
    dino_std_array = np.asarray(dino_stds, dtype=np.float32)
    split_array = np.asarray(split_values)
    oof_split_array = np.asarray(oof_split_values)
    oof_row_index_array = np.asarray(oof_row_indices, dtype=np.int64)
    model_array = np.asarray(model_values)
    raw_label_array = np.asarray(raw_labels)
    y_ai = np.where(raw_label_array == "real", 1, 0).astype(np.int64)

    with np.load(args.validation_cache, allow_pickle=False) as archive:
        checks = {}
        for split in ("core_train", "core_validation", "core_test", "reddit_test"):
            mask = split_array == split
            checks[f"{split}_labels"] = np.array_equal(
                y_ai[mask],
                np.asarray(archive[f"{split}_y"], dtype=np.int64),
            )
            checks[f"{split}_models"] = np.array_equal(
                model_array[mask],
                np.asarray(archive[f"{split}_model"]).astype(str),
            )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"streamed metadata misaligned with cache: {failed}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=feature_array,
        clip_l10=clip_array,
        dino_patch_mean=dino_mean_array,
        dino_patch_std=dino_std_array,
        feature_names=np.asarray(
            [
                "high_frequency_energy",
                "blur_score",
                "jpeg_blockiness_score",
            ]
        ),
        split=split_array,
        oof_split=oof_split_array,
        oof_row_index=oof_row_index_array,
        group=model_array,
        label=raw_label_array,
        y_ai=y_ai,
        dataset_id=np.asarray(DATASET_ID),
    )
    print(
        f"wrote {args.out} rows={len(feature_array)} "
        f"sha256={_sha256(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
