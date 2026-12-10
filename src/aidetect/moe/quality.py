"""Image-quality features used by the provisional reliability gate."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace


def jpeg_blockiness(gray: np.ndarray) -> float:
    """Measure excess gradient energy on 8-pixel JPEG block boundaries."""

    gray = np.asarray(gray, dtype=np.float64)
    if gray.ndim != 2:
        raise ValueError("gray image must be two-dimensional")
    if min(gray.shape) < 16:
        return 0.0

    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    boundary_x = dx[:, 7::8].mean()
    interior_x = np.delete(dx, np.s_[7::8], axis=1).mean()
    boundary_y = dy[7::8, :].mean()
    interior_y = np.delete(dy, np.s_[7::8], axis=0).mean()
    return float(abs(boundary_x - interior_x) + abs(boundary_y - interior_y))


def compute_quality_features(image: Image.Image) -> np.ndarray:
    """Return high-frequency energy, blur score and JPEG blockiness."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    gray = rgb.mean(axis=2)
    high_pass = gray - gaussian_filter(gray, sigma=1.5, mode="reflect")
    high_frequency_energy = float(np.mean(high_pass**2))
    laplacian_variance = float(np.var(laplace(gray, mode="reflect")))
    blur_score = float(1.0 / (1.0 + 1000.0 * laplacian_variance))
    blockiness = jpeg_blockiness(gray)
    features = np.asarray(
        [high_frequency_energy, blur_score, blockiness],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        raise ValueError("quality features contain non-finite values")
    return features
