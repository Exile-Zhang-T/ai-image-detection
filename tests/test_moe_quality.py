import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.quality import compute_quality_features, jpeg_blockiness


def test_checkerboard_has_more_high_frequency_energy_than_constant():
    checker = np.indices((64, 64)).sum(axis=0) % 2
    checker_image = Image.fromarray((checker * 255).astype(np.uint8)).convert("RGB")
    constant_image = Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).convert("RGB")

    checker_features = compute_quality_features(checker_image)
    constant_features = compute_quality_features(constant_image)

    assert checker_features.shape == (3,)
    assert np.isfinite(checker_features).all()
    assert checker_features[0] > constant_features[0]


def test_blur_score_increases_after_smoothing():
    checker = np.indices((64, 64)).sum(axis=0) % 2
    sharp = Image.fromarray((checker * 255).astype(np.uint8)).convert("RGB")
    blurred = Image.fromarray(
        (gaussian_filter(checker.astype(np.float32), sigma=2.0) * 255).astype(
            np.uint8
        )
    ).convert("RGB")

    assert compute_quality_features(blurred)[1] > compute_quality_features(sharp)[1]


def test_blockiness_detects_eight_pixel_boundaries():
    smooth = np.tile(np.linspace(0.0, 1.0, 64), (64, 1))
    blocked = smooth.copy()
    blocked[:, ::8] += 0.25

    assert jpeg_blockiness(blocked) > jpeg_blockiness(smooth)
