"""Two-instrument depth disagreement pilot."""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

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
NAMES = [
    "corr", "mae", "grad_corr", "rank_corr",
    "disagree_mean", "disagree_std", "smooth_disagree", "texture_disagree",
    "mean_a", "std_a", "mean_b", "std_b",
]


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def norm(d: np.ndarray) -> np.ndarray:
    q25, q75 = np.percentile(d, [25, 75])
    return np.clip((d - np.median(d)) / max(float(q75 - q25), 1e-6), -5, 5)


def stats(image: Image.Image, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB").resize((192, 192), Image.Resampling.LANCZOS),
                     dtype=np.float32) / 255.0
    gray = rgb.mean(2)
    a = norm(cv2.resize(a, (192, 192), interpolation=cv2.INTER_CUBIC))
    b = norm(cv2.resize(b, (192, 192), interpolation=cv2.INTER_CUBIC))
    ga = np.sqrt(
        cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    gb = np.sqrt(
        cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    tex = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    texture = cv2.blur(tex * tex, (7, 7))
    smooth = texture <= np.quantile(texture, 0.5)
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 1e-8 and b.std() > 1e-8 else 0.0
    rg = float(np.corrcoef(ga.ravel(), gb.ravel())[0, 1]) if ga.std() > 1e-8 and gb.std() > 1e-8 else 0.0
    # Spearman is a simple rank correlation over a fixed subsample.
    ra = np.argsort(np.argsort(a.ravel()[::16]))
    rb = np.argsort(np.argsort(b.ravel()[::16]))
    rk = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 1e-8 and rb.std() > 1e-8 else 0.0
    diff = np.abs(a - b)
    return np.nan_to_num(np.asarray([
        corr, float(diff.mean()), rg, rk,
        float(diff.mean()), float(diff.std()),
        float(diff[smooth].mean()), float(diff[~smooth].mean()),
        float(a.mean()), float(a.std()), float(b.mean()), float(b.std()),
    ], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class DepthModel:
    def __init__(self, name: str):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.p = AutoImageProcessor.from_pretrained(name)
        self.m = DepthAnythingForDepthEstimation.from_pretrained(name).to(self.device).eval()

    def predict(self, images: list[Image.Image], batch_size: int = 8):
        out = []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            inp = self.p(images=chunk, return_tensors="pt")
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.inference_mode():
                pred = self.m(**inp).predicted_depth.cpu().numpy()
            out.extend(pred)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "depth_disagreement_shard0_100.npz"))
    args = ap.parse_args()
    a = DepthModel("depth-anything/Depth-Anything-V2-Small-hf")
    b = DepthModel("LiheYoung/depth-anything-small-hf")
    arrays = {}
    for source, (folder, fname, label) in DATA.items():
        path = os.path.join(ROOT, "ai-image-detection", "data", "raw", folder, fname)
        images = [canonicalize(s.image) for s in iter_parquet(
            path, source=source, label=label, limit=args.limit
        )]
        da, db = a.predict(images), b.predict(images)
        arrays[source + "_dis"] = np.asarray(
            [stats(im, x, y) for im, x, y in zip(images, da, db)],
            dtype=np.float32,
        )
        print("[done]", source, len(images), flush=True)
    arrays["feature_names"] = np.asarray(NAMES)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
