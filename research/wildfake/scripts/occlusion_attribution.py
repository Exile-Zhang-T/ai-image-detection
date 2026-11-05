"""Causal occlusion attribution with frozen DINOv2 CLS embeddings."""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))
from aidetect.data import iter_parquet  # noqa: E402

DATA = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}
FEATURE_NAMES = [
    "attr_mean", "attr_std", "attr_max", "attr_top4",
    "attr_entropy", "attr_center", "attr_corner", "attr_smooth",
    "clean_norm",
]


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class Dino:
    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.p = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        self.m = AutoModel.from_pretrained("facebook/dinov2-small").to(
            self.device
        ).eval()

    def cls(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            inp = self.p(images=chunk, return_tensors="pt")
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.inference_mode():
                h = self.m(**inp).last_hidden_state[:, 0].cpu().numpy()
            out.append(h)
        return np.concatenate(out, 0)


def occluded(image: Image.Image, grid: int = 4) -> list[Image.Image]:
    a = np.asarray(image, dtype=np.float32).copy()
    h, w = a.shape[:2]
    mean = a.reshape(-1, 3).mean(0)
    ph, pw = h // grid, w // grid
    out = []
    for gy in range(grid):
        for gx in range(grid):
            b = a.copy()
            b[gy * ph:(gy + 1) * ph, gx * pw:(gx + 1) * pw] = mean
            out.append(Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)))
    return out


def attribution_features(
    clean: np.ndarray,
    occ: np.ndarray,
    grid: int = 4,
) -> np.ndarray:
    clean = clean / max(np.linalg.norm(clean), 1e-8)
    occ = occ / np.maximum(np.linalg.norm(occ, axis=1, keepdims=True), 1e-8)
    attr = 1.0 - occ @ clean
    attr = np.maximum(attr, 0.0)
    p = attr / max(attr.sum(), 1e-8)
    entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(grid * grid))
    top4 = float(np.sort(p)[-4:].sum())
    m = p.reshape(grid, grid)
    center = float(m[grid // 2 - 1:grid // 2 + 1, grid // 2 - 1:grid // 2 + 1].mean())
    corner = float(np.mean([m[0, 0], m[0, -1], m[-1, 0], m[-1, -1]]))
    smooth = float(
        np.mean(np.abs(m[:, 1:] - m[:, :-1])) + np.mean(np.abs(m[1:, :] - m[:-1, :]))
    )
    return np.nan_to_num(np.asarray([
        attr.mean(), attr.std(), attr.max(), top4,
        entropy, center, corner, smooth, np.linalg.norm(clean),
    ], dtype=np.float32), nan=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "occlusion_shard0_100.npz"))
    args = ap.parse_args()
    dino = Dino()
    out = {}
    for source, (folder, fname, label) in DATA.items():
        path = os.path.join(ROOT, "ai-image-detection", "data", "raw", folder, fname)
        ims = [canonicalize(s.image) for s in iter_parquet(
            path, source=source, label=label, limit=args.limit
        )]
        clean = dino.cls(ims)
        rows = []
        for i, im in enumerate(ims):
            occ_images = occluded(im, 4)
            occ = dino.cls(occ_images)
            rows.append(attribution_features(clean[i], occ))
        out[source + "_occ"] = np.asarray(rows, dtype=np.float32)
        print("[done]", source, len(ims), flush=True)
    out["feature_names"] = np.asarray(FEATURE_NAMES)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
