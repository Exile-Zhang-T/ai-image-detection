"""Spectral and high-pass residual features.

Motivation: generative upsampling leaves structured traces in the spectrum, but
the strength and geometry of those traces differ between GANs and diffusion
models. We compute a rotation-invariant radial profile plus peak statistics so
that the features are comparable across image sizes.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _gray(image: Image.Image) -> np.ndarray:
    a = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    return a


def radial_profile(mag: np.ndarray, nbins: int = 64) -> np.ndarray:
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    rmax = min(cy, cx)
    idx = np.clip((r / rmax * (nbins - 1)).astype(int), 0, nbins - 1)
    prof = np.bincount(idx.ravel(), weights=mag.ravel(), minlength=nbins)
    cnt = np.bincount(idx.ravel(), minlength=nbins)
    return prof / np.maximum(cnt, 1)


def spectral_features(image: Image.Image, size: int = 256, nbins: int = 64) -> np.ndarray:
    gray = _gray(image.resize((size, size), Image.BILINEAR))
    gray = gray - gray.mean()
    # window to reduce edge leakage
    wy = np.hanning(size)[:, None]
    wx = np.hanning(size)[None, :]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(gray * wy * wx)))
    logmag = np.log1p(spec)
    prof = radial_profile(logmag, nbins)

    # high-frequency energy above the radial median
    hf = gray - gaussian_filter(gray, sigma=1.0)
    stats = np.array([
        hf.std(),
        np.mean(np.abs(hf)),
        float(np.mean(hf ** 4) / (np.mean(hf ** 2) ** 2 + 1e-12)),  # kurtosis-like
        float(np.mean(np.abs(np.fft.fft2(hf)))),
    ])

    # peakiness relative to a smoothed spectrum
    peak = logmag - gaussian_filter(logmag, sigma=3)
    peak_stats = np.array([
        float(peak.max()),
        float(np.percentile(peak, 99.9)),
        float(peak.std()),
    ])
    return np.concatenate([prof, stats, peak_stats])
