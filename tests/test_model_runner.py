import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


class ModelRunnerTests(unittest.TestCase):
    def test_clip_canonicalisation_is_128_rgb(self):
        from aidetect.model_runner import canonicalize_for_clip

        image = Image.new("L", (80, 40), color=127)
        result = canonicalize_for_clip(image)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, (128, 128))

    def test_detector_returns_contract_from_injected_features(self):
        from aidetect.model_runner import FrozenDetector

        bundle = {
            "clip_mean": np.array([0.0]),
            "clip_scale": np.array([1.0]),
            "clip_coef": np.array([2.0]),
            "clip_intercept": np.array(0.0),
            "dino_mean": np.array([0.0]),
            "dino_scale": np.array([1.0]),
            "dino_coef": np.array([2.0]),
            "dino_intercept": np.array(0.0),
            "threshold": np.array(0.8),
            "model_version": np.array("test-v1"),
            "label_map": np.array(["real", "ai"]),
        }

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.png"
            Image.new("RGB", (16, 16), "blue").save(image_path)
            detector = FrozenDetector(
                bundle,
                feature_extractor=lambda _: (
                    np.array([[1.0]]),
                    np.array([[1.0]]),
                ),
            )
            result = detector.predict(image_path)

        self.assertEqual(result["prediction"], "ai")
        self.assertAlmostEqual(result["model_score"], 1 / (1 + np.exp(-2.0)))
        self.assertEqual(result["threshold"], 0.8)
        self.assertIsNone(result["calibrated_probability"])
        self.assertEqual(result["model_version"], "test-v1")


if __name__ == "__main__":
    unittest.main()
