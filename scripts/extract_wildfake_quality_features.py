"""Stream public WildFake images and persist only three quality features."""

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

from aidetect.moe.quality import compute_quality_features  # noqa: E402


DATASET_ID = "buxtcodes/WildFake-Sample"
DEFAULT_CLIP_CACHE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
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
        default=REPO / "experiments/moe/wildfake_quality_features.npz",
    )
    parser.add_argument("--limit", type=int, default=30000)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional temporary Hugging Face cache directory.",
    )
    parser.add_argument(
        "--validation-cache",
        type=Path,
        default=DEFAULT_CLIP_CACHE,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("limit must be positive")

    manifest_path = Path(
        hf_hub_download(
            DATASET_ID,
            "manifest.csv",
            repo_type="dataset",
        )
    )
    manifest_sha256 = _sha256(manifest_path)

    features = []
    groups = []
    labels = []
    conditions = []
    dims = []
    files = sorted(HfApi().list_repo_files(DATASET_ID, repo_type="dataset"))
    parquet_files = [name for name in files if name.startswith("data/train-")]
    if not parquet_files:
        raise RuntimeError("dataset exposes no data/train-*.parquet files")

    with tempfile.TemporaryDirectory(
        dir=args.cache_dir,
        prefix="wildfake-quality-",
    ) as cache_dir:
        progress = tqdm(total=args.limit, unit="image")
        for shard in parquet_files:
            if len(features) >= args.limit:
                break
            shard_path = Path(
                hf_hub_download(
                    DATASET_ID,
                    shard,
                    repo_type="dataset",
                    cache_dir=cache_dir,
                )
            )
            parquet = ParquetFile(shard_path)
            for batch in parquet.iter_batches(
                batch_size=128,
                columns=[
                    "image_bytes",
                    "split",
                    "group",
                    "condition",
                    "width",
                    "height",
                ],
            ):
                for row in batch.to_pylist():
                    if len(features) >= args.limit:
                        break
                    image = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
                    features.append(compute_quality_features(image))
                    groups.append(str(row["group"]))
                    labels.append(0 if row["split"] == "fake" else 1)
                    conditions.append(str(row["condition"]))
                    dims.append([int(row["width"]), int(row["height"])])
                    progress.update(1)
            print(f"finished {shard}; processed {len(features)}", flush=True)
        progress.close()

    feature_array = np.asarray(features, dtype=np.float32)
    group_array = np.asarray(groups)
    label_array = np.asarray(labels, dtype=np.int64)
    condition_array = np.asarray(conditions)
    dim_array = np.asarray(dims, dtype=np.int32)

    if args.limit == 30000:
        with np.load(args.validation_cache, allow_pickle=False) as archive:
            checks = {
                "group": np.array_equal(group_array, archive["group"].astype(str)),
                "label": np.array_equal(label_array, archive["y"].astype(np.int64)),
                "condition": np.array_equal(
                    condition_array,
                    archive["condition"].astype(str),
                ),
                "dims": np.array_equal(dim_array, archive["dims"].astype(np.int32)),
            }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError(f"streamed metadata misaligned with cache: {failed}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=feature_array,
        row_index=np.arange(len(feature_array), dtype=np.int64),
        feature_names=np.asarray(
            [
                "high_frequency_energy",
                "blur_score",
                "jpeg_blockiness_score",
            ]
        ),
        group=group_array,
        y=label_array,
        condition=condition_array,
        dims=dim_array,
        dataset_id=np.asarray(DATASET_ID),
        manifest_sha256=np.asarray(manifest_sha256),
    )
    print(
        f"wrote {args.out} rows={len(feature_array)} "
        f"sha256={_sha256(args.out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
