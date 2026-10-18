"""Where do generator fingerprints live in cycles-per-pixel?

Hypothesis: upsampling artefacts are tied to the generator's native pixel grid.
If sources have different native resolutions, the artefacts sit at different
*image* frequencies, and resampling moves them again. This script measures the
dominant spectral peak at native resolution, before any resizing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet"),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet"),
    "vqdm": ("GenImage_VQDM", "train-00000-of-00032.parquet"),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet"),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet"),
}


def radial_spectrum(gray: np.ndarray, nbins: int = 128) -> tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    g = gray - gray.mean()
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * wy * wx)))
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    # normalise by the shorter side: 1.0 corresponds to Nyquist
    rmax = min(cy, cx)
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2) / max(rmax, 1)
    idx = np.clip((r * (nbins - 1)).astype(int), 0, nbins - 1)
    prof = np.bincount(idx.ravel(), weights=mag.ravel(), minlength=nbins)
    cnt = np.bincount(idx.ravel(), minlength=nbins)
    prof = prof / np.maximum(cnt, 1)
    freqs = np.linspace(0, 1.0, nbins)  # fraction of Nyquist
    return freqs, prof


def peak_frequency(freqs: np.ndarray, prof: np.ndarray) -> tuple[float, float]:
    """Largest excess over a local median baseline in the mid/high band."""
    from scipy.ndimage import median_filter

    lo = np.searchsorted(freqs, 0.20)
    hi = np.searchsorted(freqs, 0.95)
    p = prof[lo:hi]
    if len(p) < 12:
        return float("nan"), float("nan")
    base = median_filter(p, size=11, mode="nearest")
    ratio = np.log1p(p) - np.log1p(np.maximum(base, 1e-9))
    i = int(np.argmax(ratio))
    return float(freqs[lo + i]), float(ratio[i])


def spectrum_stats(freqs: np.ndarray, prof: np.ndarray) -> dict:
    """Slope and band ratios, robust to the exact peak location."""
    total = prof.sum() + 1e-12
    hi = prof[freqs >= 0.50].sum() / total
    mid = prof[(freqs >= 0.20) & (freqs < 0.50)].sum() / total
    # log-log slope over 0.1-0.9 Nyquist
    m = (freqs >= 0.10) & (freqs <= 0.90) & (prof > 0)
    slope = float(np.polyfit(np.log(freqs[m]), np.log(prof[m]), 1)[0]) if m.sum() > 5 else float("nan")
    return {"high_ratio": float(hi), "mid_ratio": float(mid), "slope": slope}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "native_spectra.json"))
    args = ap.parse_args()

    out = {}
    for name, (folder, fname) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        if not os.path.exists(path):
            print(f"[skip] {name}")
            continue
        peaks, heights, sizes, stats = [], [], [], []
        for i, s in enumerate(iter_parquet(path, source=name, label=0, limit=args.limit)):
            gray = np.asarray(s.image.convert("L"), dtype=np.float64) / 255.0
            sizes.append(gray.shape)
            freqs, prof = radial_spectrum(gray)
            f, h = peak_frequency(freqs, prof)
            stats.append(spectrum_stats(freqs, prof))
            if np.isfinite(f):
                peaks.append(f)
                heights.append(h)
        peaks = np.asarray(peaks)
        out[name] = {
            "n": len(peaks),
            "native_shapes": sorted({tuple(map(int, s)) for s in sizes})[:6],
            "peak_freq_median": float(np.median(peaks)) if len(peaks) else None,
            "peak_freq_iqr": [float(np.percentile(peaks, 25)), float(np.percentile(peaks, 75))]
            if len(peaks) else None,
            "peak_hist": np.histogram(peaks, bins=10, range=(0, 1))[0].tolist()
            if len(peaks) else None,
            "high_ratio_median": float(np.median([s["high_ratio"] for s in stats])) if stats else None,
            "mid_ratio_median": float(np.median([s["mid_ratio"] for s in stats])) if stats else None,
            "slope_median": float(np.median([s["slope"] for s in stats])) if stats else None,
        }
        print(f"{name:8s} n={len(peaks):4d} shapes={out[name]['native_shapes'][:2]} "
              f"peak={out[name]['peak_freq_median']} high={out[name]['high_ratio_median']:.3f} "
              f"mid={out[name]['mid_ratio_median']:.3f} slope={out[name]['slope_median']:.2f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
