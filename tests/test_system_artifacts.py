import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.inference import load_model_bundle  # noqa: E402
from aidetect.system import DomainRouter, LegacyCalibration, ModernProbe  # noqa: E402


ARTIFACTS = REPO / "artifacts" / "models"


@unittest.skipUnless(
    (ARTIFACTS / "openfake_modern_clip_v1.npz").is_file(),
    "modern branch artifact is not present",
)
class SystemArtifactTests(unittest.TestCase):
    def test_modern_branch_artifact(self):
        probe = ModernProbe.load(ARTIFACTS / "openfake_modern_clip_v1.npz")
        self.assertEqual(probe.mean.shape, (768,))
        self.assertEqual(probe.model_version, "openfake-modern-clip-v1")
        self.assertGreater(probe.temperature, 0)
        self.assertTrue(0 < probe.threshold < 1)
        self.assertTrue(0 < probe.calibrated_threshold < 1)

    def test_router_artifact(self):
        router = DomainRouter.load(ARTIFACTS / "domain_router_legacy_vs_modern_v1.npz")
        self.assertEqual(router.mean.shape, (768,))
        self.assertEqual(router.low_logit, -1.0)
        self.assertEqual(router.high_logit, 1.0)
        self.assertEqual(router.model_version, "domain-router-legacy-vs-modern-v1")

    def test_legacy_calibration_artifact(self):
        calibration = LegacyCalibration.load(ARTIFACTS / "legacy_calibration_v1.npz")
        self.assertGreater(calibration.temperature, 0)
        self.assertTrue(0 < calibration.threshold_raw < 1)
        self.assertTrue(0 < calibration.threshold_calibrated < 1)

    def test_legacy_and_specialist_bundles_load(self):
        for name in (
            "clipdino_mean_latefusion_v1.npz",
            "cifake32_clipdino_specialist_v1.npz",
        ):
            bundle = load_model_bundle(ARTIFACTS / name)
            self.assertEqual(bundle["label_map"].tolist(), ["real", "ai"])
            self.assertEqual(bundle["clip_coef"].shape, (768,))
            self.assertEqual(bundle["dino_coef"].shape, (384,))

    def test_router_is_monotonic_in_its_direction(self):
        router = DomainRouter.load(ARTIFACTS / "domain_router_legacy_vs_modern_v1.npz")
        mean = router.mean
        feature = mean + router.coef
        logit = router.logits(feature[None, :])[0]
        self.assertGreater(logit, router.high_logit)


if __name__ == "__main__":
    unittest.main()
