"""Extract transformation-response signatures from low-level image statistics."""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))
from aidetect.data import iter_parquet  # noqa: E402

DATA_ROOTS = {
    0: os.path.join(ROOT, "ai-image-detection", "data", "raw"),
    1: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
    2: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
}
FILES = {
    "real": ("ImageNet_val", "validation-{shard:05d}-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-{shard:05d}-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-{shard:05d}-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-{shard:05d}-of-00021.parquet", 1),
    "vqdm": ("GenImage_VQDM", "train-{shard:05d}-of-00032.parquet", 1),
    "midjourney": ("GenImage_MidJourney", "train-{shard:05d}-of-00402.parquet", 1),
    "wukong": ("GenImage_wukong", "train-{shard:05d}-of-00157.parquet", 1),
}

CONDITIONS = [
    "clean",
    "jpeg50",
    "jpeg70",
    "jpeg90",
    "down50",
    "down75",
    "blur05",
    "blur10",
    "blur20",
    "noise01",
    "noise05",
    "gamma08",
    "gamma12",
]
DESCRIPTOR_NAMES = [
    "hf_ratio",
    "spectral_slope",
    "grad_mean",
    "grad_p90",
    "texture_energy",
    "saturation_mean",
    "saturation_std",
    "channel_corr",
    "intensity_entropy",
]


def descriptor(image: Image.Image, size: int = 256) -> np.ndarray:
    rgb = np.asarray(
        image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    gray = rgb.mean(axis=2)
    g = gray - gray.mean()
    fft = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    cy, cx = size // 2, size // 2
    y, x = np.ogrid[:size, :size]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2) / max(cy, 1)
    total = float(fft.sum() + 1e-8)
    hf_ratio = float(fft[r > 0.35].sum() / total)
    lo = (r > 0.05) & (r < 0.9) & (fft > 0)
    slope = (
        float(np.polyfit(np.log(r[lo]), np.log(fft[lo]), 1)[0])
        if lo.sum() > 10
        else 0.0
    )
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    tex = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    flat = rgb.reshape(-1, 3)
    corr = np.corrcoef(flat, rowvar=False)
    channel_corr = float(
        (corr[0, 1] + corr[0, 2] + corr[1, 2]) / 3.0
    )
    hist = np.histogram(gray, bins=32, range=(0, 1))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(p)))
    return np.nan_to_num(
        np.asarray(
            [
                hf_ratio,
                slope,
                float(grad.mean()),
                float(np.quantile(grad, 0.90)),
                float(np.mean(tex * tex)),
                float(sat.mean()),
                float(sat.std()),
                channel_corr,
                entropy,
            ],
            dtype=np.float32,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def transform(image: Image.Image, condition: str, seed: int) -> Image.Image:
    im = image.convert("RGB")
    if condition == "clean":
        return im
    if condition.startswith("jpeg"):
        q = int(condition[4:])
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if condition.startswith("down"):
        scale = 0.5 if condition == "down50" else 0.75
        w, h = im.size
        small = im.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
        return small.resize(im.size, Image.Resampling.BILINEAR)
    if condition.startswith("blur"):
        sigma = {"blur05": 0.5, "blur10": 1.0, "blur20": 2.0}[condition]
        return im.filter(ImageFilter.GaussianBlur(sigma))
    if condition.startswith("noise"):
        sigma = 0.01 if condition == "noise01" else 0.05
        rng = np.random.RandomState(seed)
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0, sigma, a.shape), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    if condition.startswith("gamma"):
        gamma = 0.8 if condition == "gamma08" else 1.2
        a = np.asarray(im, dtype=np.float32) / 255.0
        return Image.fromarray(
            np.clip(a ** gamma * 255, 0, 255).astype(np.uint8)
        )
    raise ValueError(condition)


def canonicalize(image: Image.Image, size: int = 256, quality: int = 90) -> Image.Image:
    im = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def extract_one(image: Image.Image, seed: int = 0, canonical: bool = False) -> np.ndarray:
    if canonical:
        image = canonicalize(image)
    clean = descriptor(image)
    response = []
    for condition in CONDITIONS:
        cur = descriptor(transform(image, condition, seed))
        if condition == "clean":
            continue
        response.extend((cur - clean).tolist())
    return np.asarray(np.r_[clean, response], dtype=np.float32)


def feature_names() -> list[str]:
    names = ["static_" + x for x in DESCRIPTOR_NAMES]
    for condition in CONDITIONS[1:]:
        names += [condition + "_" + x for x in DESCRIPTOR_NAMES]
    return names


def _path(source: str, shard: int) -> str | None:
    folder, template, _ = FILES[source]
    p = os.path.join(DATA_ROOTS[shard], folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(
    shards: Iterable[int],
    limit: int,
    sources: list[str],
    out: str,
    canonical: bool = False,
) -> None:
    arrays: dict[str, list[np.ndarray]] = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            rows = []
            for i, sample in enumerate(
                iter_parquet(
                    path,
                    source=source,
                    label=FILES[source][2],
                    limit=limit,
                )
            ):
                rows.append(
                    extract_one(
                        sample.image,
                        seed=shard * 100000 + i,
                        canonical=canonical,
                    )
                )
                if (i + 1) % 100 == 0:
                    print(f"  {source} shard {shard}: {i + 1}/{limit}", flush=True)
            arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
            print(f"[done] {source} shard {shard}: {len(rows)}", flush=True)
    payload = {
        source + "_resp": np.concatenate(blocks, axis=0)
        for source, blocks in arrays.items()
    }
    payload["feature_names"] = np.asarray(feature_names())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "response_spectroscopy.npz"))
    ap.add_argument("--canonical", action="store_true",
                    help="resize to 256 and re-encode q90 before applying probes")
    args = ap.parse_args()
    shards = [int(x) for x in args.shards.split(",") if x.strip()]
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    extract_cache(shards, args.limit, sources, args.out, canonical=args.canonical)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
