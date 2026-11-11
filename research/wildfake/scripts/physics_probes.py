"""Mechanism 1: physical consistency probes.

Computes four probes on the native image:
  P1 shot-noise law (variance vs intensity)
  P2 CFA / demosaicing periodic correlations
  P3 JPEG grid alignment
  P4 noise-content independence

Run with --native to keep sensor traces, or --canonical128 to test whether the
probes survive the shared preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import laplace, sobel, uniform_filter

ROOT = "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted"
AI = "/Users/zhangjintong/HKUST/ai-image-detection"
sys.path.insert(0, os.path.join(AI, "src"))

from aidetect.data import iter_parquet  # noqa: E402

DATA = os.path.join(AI, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}


def canonicalize(im, size=128, quality=90):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def center_crop(im, size=128):
    """Native-pixel crop: no resampling, so sensor traces survive."""
    w, h = im.size
    if w < size or h < size:
        return im.resize((size, size), Image.LANCZOS)
    left, top = (w - size) // 2, (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def shot_noise(gray):
    """P1: fit local noise magnitude against local intensity."""
    lap = laplace(gray)
    local_mean = uniform_filter(gray, 5)
    local_noise = 1.4826 * uniform_filter(np.abs(lap), 5)
    edges = np.linspace(0, 1, 9)
    xs, ys = [], []
    for i in range(len(edges) - 1):
        m = (local_mean >= edges[i]) & (local_mean < edges[i + 1])
        if m.sum() > 50:
            xs.append(float(local_mean[m].mean()))
            ys.append(float(local_noise[m].mean()))
    if len(xs) < 3:
        return [0.0] * 5
    a, b = np.polyfit(xs, ys, 1)
    pred = a * np.asarray(xs) + b
    ss_res = float(((np.asarray(ys) - pred) ** 2).sum())
    ss_tot = float(((np.asarray(ys) - np.mean(ys)) ** 2).sum())
    r2 = 1 - ss_res / (ss_tot + 1e-9)
    return [float(a), float(b), float(r2), float(np.median(ys)), float(len(xs))]


def cfa(gray, rgb):
    """P2: 2x2 periodic cross-channel correlations (demosaicing traces)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    d = r - g
    e = g - b
    out = []
    for arr in (d, e):
        phases = [arr[0::2, 0::2], arr[0::2, 1::2],
                  arr[1::2, 0::2], arr[1::2, 1::2]]
        # normalise by the global variance so the feature is scale-free
        v = np.asarray([float(p.var()) for p in phases])
        v = v / (v.mean() + 1e-12)
        out.extend(v.tolist())
        out.append(float(v.max() / (v.min() + 1e-12)))
    out.append(float(gray.std()))
    return out


def jpeg_grid(gray):
    """P3: 8x8 block-boundary energy across phases."""
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    energies = []
    for phase in range(8):
        idx = np.arange(phase, dx.shape[1], 8)
        energies.append(float(dx[:, idx].mean()) if len(idx) else 0.0)
    energies = np.asarray(energies)
    coherence = float(energies.max() / (energies.mean() + 1e-12))
    boundary = float(energies.max() / (np.median(energies) + 1e-12))
    return [coherence, boundary, float(energies.std())]


def noise_content(gray):
    """P4: correlation between structure energy and noise magnitude."""
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    structure = uniform_filter(np.hypot(gx, gy), 5)
    noise = uniform_filter(np.abs(laplace(gray)), 5)
    s = structure.ravel()
    n = noise.ravel()
    if s.std() < 1e-9 or n.std() < 1e-9:
        return [0.0]
    return [float(np.corrcoef(s, n)[0, 1])]


def features(im):
    rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    gray = rgb.mean(axis=2)
    return np.asarray(shot_noise(gray) + cfa(gray, rgb) +
                      jpeg_grid(gray) + noise_content(gray), dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--mode", choices=["native", "canonical", "crop"], default="native")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pcp_features.npz"))
    args = ap.parse_args()

    out = {}
    for name, (folder, fname, label) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        X, y = [], []
        for s in iter_parquet(path, source=name, label=label, limit=args.limit):
            if args.mode == "native":
                im = s.image
            elif args.mode == "crop":
                im = center_crop(s.image)
            else:
                im = canonicalize(s.image)
            X.append(features(im))
            y.append(label)
        out[name + "_x"] = np.asarray(X)
        out[name + "_y"] = np.asarray(y)
        print(name, np.asarray(X).shape, flush=True)

    np.savez_compressed(args.out, **out)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
