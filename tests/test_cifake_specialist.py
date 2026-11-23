import sys
import unittest
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


class CIFAKEspecialistTests(unittest.TestCase):
    def test_frozen_specialist_bundle_contract(self):
        from aidetect.inference import load_model_bundle

        bundle = load_model_bundle(
            REPO / "artifacts/models/cifake32_clipdino_specialist_v1.npz"
        )
        self.assertEqual(
            str(np.asarray(bundle["model_version"]).reshape(())),
            "cifake32-clipdino-specialist-v1",
        )
        self.assertEqual(bundle["clip_mean"].shape, (768,))
        self.assertEqual(bundle["dino_mean"].shape, (384,))
        self.assertTrue(np.isfinite(float(bundle["threshold"].reshape(()))))


if __name__ == "__main__":
    unittest.main()
