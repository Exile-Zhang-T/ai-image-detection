"""Extract frozen features and quality signals from a local StyleGAN3 dataset."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from aidetect.moe.quality import compute_quality_features  # noqa: E402
from external_validation import FrozenBatchExtractor  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/stylegan3_quality_features.npz",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted(
        path
        for path in args.root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"no images found under {args.root}")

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
    groups = []
    image_hashes = []
    progress = tqdm(total=len(paths), desc="StyleGAN3", unit="image")
    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start:start + args.batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        clip_batch, dino_batch, dino_std_batch = (
            extractor.extract_feature_bundle(images)
        )
        for path, image, clip_value, dino_mean, dino_std in zip(
            batch_paths,
            images,
            clip_batch,
            dino_batch,
            dino_std_batch,
            strict=True,
        ):
            parts = {part.lower() for part in path.parts}
            if "fake" in parts:
                label = 1
            elif "real" in parts:
                label = 0
            else:
                raise ValueError(f"cannot infer real/fake label from {path}")
            quality.append(compute_quality_features(image))
            clip_features.append(clip_value)
            dino_means.append(dino_mean)
            dino_stds.append(dino_std)
            labels.append(label)
            groups.append(path.parent.name)
            image_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            progress.update(1)
    progress.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(quality, dtype=np.float32),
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
        group=np.asarray(groups),
        image_sha256=np.asarray(image_hashes),
    )
    print(f"wrote {args.out} rows={len(labels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
