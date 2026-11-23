import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


class InferenceBundleTests(unittest.TestCase):
    def _bundle(self):
        try:
            from aidetect.inference import required_fields
        except (ImportError, AttributeError) as exc:
            self.fail(f"aidetect.inference is incomplete: {exc}")

        values = {
            name: 0.0
            for name in required_fields()
        }
        values.update(
            {
                "clip_mean": np.array([0.0]),
                "clip_scale": np.array([1.0]),
                "clip_coef": np.array([2.0]),
                "clip_intercept": np.array(0.0),
                "dino_mean": np.array([0.0]),
                "dino_scale": np.array([1.0]),
                "dino_coef": np.array([1.0]),
                "dino_intercept": np.array(0.0),
                "threshold": np.array(0.5),
                "model_version": np.array("test-v1"),
                "label_map": np.array(["real", "ai"]),
            }
        )
        return values

    def test_late_fusion_is_mean_of_branch_probabilities(self):
        try:
            from aidetect.inference import late_fusion_score
        except (ImportError, AttributeError) as exc:
            self.fail(f"late_fusion_score is missing: {exc}")

        score = late_fusion_score(
            self._bundle(),
            clip_features=np.array([[1.0]]),
            dino_features=np.array([[2.0]]),
        )
        p_clip = 1.0 / (1.0 + math.exp(-2.0))
        p_dino = 1.0 / (1.0 + math.exp(-2.0))
        self.assertAlmostEqual(float(score[0]), 0.5 * (p_clip + p_dino), places=7)

    def test_branch_probabilities_are_returned_separately(self):
        from aidetect.inference import branch_probabilities

        p_clip, p_dino = branch_probabilities(
            self._bundle(),
            clip_features=np.array([[1.0]]),
            dino_features=np.array([[2.0]]),
        )
        self.assertAlmostEqual(
            float(p_clip[0]), 1.0 / (1.0 + math.exp(-2.0)), places=7
        )
        self.assertAlmostEqual(
            float(p_dino[0]), 1.0 / (1.0 + math.exp(-2.0)), places=7
        )

    def test_bundle_loader_rejects_missing_fields(self):
        try:
            from aidetect.inference import load_model_bundle
        except (ImportError, AttributeError) as exc:
            self.fail(f"load_model_bundle is missing: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.npz"
            np.savez_compressed(path, clip_mean=np.zeros(1))
            with self.assertRaisesRegex(ValueError, "missing bundle fields"):
                load_model_bundle(path)

    def test_prediction_uses_frozen_threshold(self):
        try:
            from aidetect.inference import prediction_from_score
        except (ImportError, AttributeError) as exc:
            self.fail(f"prediction_from_score is missing: {exc}")

        bundle = self._bundle()
        self.assertEqual(prediction_from_score(bundle, 0.5), "real")
        self.assertEqual(prediction_from_score(bundle, 0.5001), "ai")


if __name__ == "__main__":
    unittest.main()
