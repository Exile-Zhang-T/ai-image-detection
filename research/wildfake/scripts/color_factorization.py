"""Log-color gradient factorization and illuminant-consistency probes."""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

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
}
FEATURE_NAMES = [
    "common_fraction",
    "chromatic_fraction",
    "rg_grad_corr",
    "rb_grad_corr",
    "gb_grad_corr",
    "chroma_energy",
    "illum_dispersion",
    "illum_range",
    "saturation_mean",
    "saturation_std",
    "bright_fraction",
    "specular_fraction",
    "shadow_fraction",
    "color_entropy",
    "luma_grad_mean",
]


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def color_stats(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(canonicalize(image), dtype=np.float32) / 255.0
    log_rgb = np.log(np.clip(rgb, 1.0 / 255.0, 1.0))
    grads = []
    for c in range(3):
        gx = cv2.Sobel(log_rgb[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(log_rgb[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
        grads.append((gx, gy))
    # Common-mode gradient and chromatic residual at each pixel.
    sx = sum(g[0] for g in grads) / 3.0
    sy = sum(g[1] for g in grads) / 3.0
    common = sx * sx + sy * sy
    total = sum(g[0] ** 2 + g[1] ** 2 for g in grads)
    common_frac = float(common.sum() / max(total.sum(), 1e-8))
    chroma_frac = 1.0 - common_frac
    corr = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        va = grads[a][0].ravel() ** 2 + grads[a][1].ravel() ** 2
        vb = grads[b][0].ravel() ** 2 + grads[b][1].ravel() ** 2
        corr.append(float(np.corrcoef(va, vb)[0, 1]) if np.std(va) > 1e-9 and np.std(vb) > 1e-9 else 0.0)
    gray = log_rgb.mean(axis=2)
    chroma = log_rgb - gray[:, :, None]
    chroma_energy = float(np.mean(np.sum(chroma ** 2, axis=2)))
    # Local grey-world chromaticity: a single illumination should make block
    # estimates cluster even when content changes.
    blocks = []
    for y in range(0, 256, 64):
        for x in range(0, 256, 64):
            p = log_rgb[y:y + 64, x:x + 64].reshape(-1, 3).mean(0)
            p = p - p.mean()
            blocks.append(p / max(np.linalg.norm(p), 1e-8))
    blocks = np.asarray(blocks)
    illum_dispersion = float(np.mean(np.linalg.norm(blocks - blocks.mean(0), axis=1))) if len(blocks) else 0.0
    illum_range = float(np.ptp(blocks, axis=0).mean()) if len(blocks) else 0.0
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    sat = maxc - minc
    bright = maxc > 0.98
    specular = bright & (sat < 0.08)
    shadow = (maxc < 0.08) & (sat > 0.05)
    hist = np.histogram(cv2.cvtColor((rgb * 255).astype(np.uint8),
                                     cv2.COLOR_RGB2HSV)[:, :, 0], bins=32, range=(0, 180))[0]
    hp = hist / max(hist.sum(), 1)
    color_entropy = float(-np.sum(hp[hp > 0] * np.log(hp[hp > 0])) / np.log(len(hp)))
    gray_grad = np.sqrt(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    return np.nan_to_num(np.asarray(
        [
            common_frac,
            chroma_frac,
            corr[0],
            corr[1],
            corr[2],
            chroma_energy,
            illum_dispersion,
            illum_range,
            float(sat.mean()),
            float(sat.std()),
            float(bright.mean()),
            float(specular.mean()),
            float(shadow.mean()),
            color_entropy,
            float(gray_grad.mean()),
        ],
        dtype=np.float32,
    ), nan=0.0, posinf=0.0, neginf=0.0)


def _path(source: str, shard: int) -> str | None:
    folder, template, _ = FILES[source]
    p = os.path.join(DATA_ROOTS[shard], folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(shards: Iterable[int], limit: int, sources: list[str], out: str):
    arrays = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            rows = []
            for i, sample in enumerate(
                iter_parquet(path, source=source, label=FILES[source][2], limit=limit)
            ):
                rows.append(color_stats(sample.image))
                if (i + 1) % 100 == 0:
                    print(f"  {source} shard {shard}: {i + 1}/{limit}", flush=True)
            arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
            print(f"[done] {source} shard {shard}: {len(rows)}", flush=True)
    payload = {source + "_color": np.concatenate(v, 0) for source, v in arrays.items()}
    payload["feature_names"] = np.asarray(FEATURE_NAMES)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "color_factorization.npz"))
    args = ap.parse_args()
    extract_cache(
        [int(x) for x in args.shards.split(",") if x.strip()],
        args.limit,
        [x.strip() for x in args.sources.split(",") if x.strip()],
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
