import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.adaptation import TargetProfile, TargetSelector  # noqa: E402
from aidetect.system import SystemDetector  # noqa: E402


def _legacy_bundle(version: str, threshold: float = 0.5) -> dict:
    return {
        "clip_mean": np.zeros(2),
        "clip_scale": np.ones(2),
        "clip_coef": np.array([1.0, 0.0]),
        "clip_intercept": np.array(0.0),
        "dino_mean": np.zeros(2),
        "dino_scale": np.ones(2),
        "dino_coef": np.array([1.0, 0.0]),
        "dino_intercept": np.array(0.0),
        "threshold": np.array(threshold),
        "model_version": np.array(version),
        "label_map": np.array(["real", "ai"]),
    }


def _modern_bundle() -> dict:
    return {
        "mean": np.zeros(2),
        "scale": np.ones(2),
        "coef": np.array([1.0, 0.0]),
        "intercept": np.array(0.0),
        "threshold": np.array(0.5),
        "temperature": np.array(1.0),
        "calibrated_threshold": np.array(0.5),
        "model_version": np.array("modern-test"),
    }


def _router_bundle() -> dict:
    return {
        "mean": np.zeros(2),
        "scale": np.ones(2),
        "coef": np.array([1.0, 0.0]),
        "intercept": np.array(0.0),
        "low_logit": np.array(-1.0),
        "high_logit": np.array(1.0),
        "temperature": np.array(1.0),
        "model_version": np.array("router-test"),
    }


def _calibration() -> dict:
    return {
        "temperature": np.array(1.0),
        "threshold_raw": np.array(0.5),
        "threshold_calibrated": np.array(0.5),
    }


class SystemDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = SystemDetector(
            _legacy_bundle("legacy-test"),
            _modern_bundle(),
            _legacy_bundle("specialist-test"),
            _router_bundle(),
            _calibration(),
        )

    def test_legacy_route(self):
        result = self.detector.predict_features(
            np.array([[-2.0, 0.0]]),
            np.array([[-2.0, 0.0]]),
            width=256,
            height=256,
        )
        self.assertEqual(result["route"], "legacy")
        self.assertEqual(result["decision"], "real")
        self.assertAlmostEqual(result["model_score"], 1 / (1 + np.exp(2.0)), places=6)

    def test_modern_route(self):
        result = self.detector.predict_features(
            np.array([[2.0, 0.0]]),
            np.array([[2.0, 0.0]]),
            width=1024,
            height=1024,
        )
        self.assertEqual(result["route"], "modern")
        self.assertEqual(result["decision"], "ai")
        self.assertAlmostEqual(result["model_score"], 1 / (1 + np.exp(-2.0)), places=6)
        self.assertIsNotNone(result["calibrated_probability"])

    def test_unknown_route_abstains(self):
        result = self.detector.predict_features(
            np.array([[0.0, 0.0]]),
            np.array([[0.0, 0.0]]),
            width=1024,
            height=1024,
        )
        self.assertEqual(result["route"], "unknown")
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["abstain_reason"], "unknown_domain")
        self.assertIsNone(result["model_score"])

    def test_low_resolution_routes_to_specialist(self):
        result = self.detector.predict_features(
            np.array([[2.0, 0.0]]),
            np.array([[2.0, 0.0]]),
            width=32,
            height=32,
        )
        self.assertEqual(result["route"], "low_res_specialist")
        self.assertEqual(result["domain"], "low_res_32")
        self.assertEqual(result["decision"], "ai")
        self.assertIsNone(result["calibrated_probability"])

    def test_low_resolution_specialist_temperature(self):
        specialist = _legacy_bundle("specialist-test")
        specialist["temperature"] = np.asarray(0.5)
        detector = SystemDetector(
            _legacy_bundle("legacy-test"),
            _modern_bundle(),
            specialist,
            _router_bundle(),
            _calibration(),
        )
        result = detector.predict_features(
            np.array([[2.0, 0.0]]),
            np.array([[2.0, 0.0]]),
            width=32,
            height=32,
        )
        self.assertEqual(result["calibration"], "temperature")
        self.assertIsNotNone(result["calibrated_probability"])
        self.assertIsNotNone(result["calibrated_threshold"])
        self.assertEqual(result["decision"], "ai")

    def test_predict_reads_image_size_and_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            Image.new("RGB", (64, 64), color=(128, 128, 128)).save(path)
            detector = SystemDetector(
                _legacy_bundle("legacy-test"),
                _modern_bundle(),
                _legacy_bundle("specialist-test"),
                _router_bundle(),
                _calibration(),
                feature_extractor=lambda _: (np.array([[-2.0, 0.0]]), np.array([[-2.0, 0.0]])),
            )
            result = detector.predict(path)
        self.assertEqual(result["input"]["width"], 64)
        self.assertEqual(result["route"], "legacy")

    def test_rejects_out_of_range_abstain_margin(self):
        with self.assertRaises(ValueError):
            SystemDetector(
                _legacy_bundle("legacy-test"),
                _modern_bundle(),
                _legacy_bundle("specialist-test"),
                _router_bundle(),
                _calibration(),
                abstain_margin=0.5,
            )


    def _profile(self, branch: str = "modern_clip") -> TargetProfile:
        return TargetProfile(
            domain="target-test",
            branch=branch,
            platt_slope=1.0,
            platt_intercept=0.0,
            threshold_raw=0.5,
            threshold_calibrated=0.5,
            target_fpr=0.01,
            adaptation_auroc=0.9,
            n_real=10,
            n_fake=10,
            candidate_aurocs={"legacy_fusion": 0.7, "legacy_clip": 0.8, "modern_clip": 0.9},
        )

    def test_declared_target_profile_bypasses_router(self):
        result = self.detector.predict_features(
            np.array([[0.0, 0.0]]),
            np.array([[0.0, 0.0]]),
            width=1024,
            height=1024,
            target_profile=self._profile("modern_clip"),
        )
        self.assertEqual(result["route"], "target_profile")
        self.assertEqual(result["domain"], "target-test")
        self.assertEqual(result["route_reason"], "declared_target_profile")
        self.assertEqual(result["calibration"], "platt")
        self.assertEqual(result["decision"], "real")
        self.assertEqual(result["target_profile"]["branch"], "modern_clip")

    def test_target_profile_can_select_legacy_clip(self):
        result = self.detector.predict_features(
            np.array([[-2.0, 0.0]]),
            np.array([[2.0, 0.0]]),
            width=1024,
            height=1024,
            target_profile=self._profile("legacy_clip"),
        )
        self.assertEqual(result["route"], "target_profile")
        self.assertAlmostEqual(result["model_score"], 1 / (1 + np.exp(2.0)), places=6)
        self.assertEqual(result["decision"], "real")

    def test_target_profile_overrides_low_resolution_route(self):
        result = self.detector.predict_features(
            np.array([[2.0, 0.0]]),
            np.array([[2.0, 0.0]]),
            width=32,
            height=32,
            target_profile=self._profile("modern_clip"),
        )
        self.assertEqual(result["route"], "target_profile")
        self.assertEqual(result["decision"], "ai")

    def _selector(self) -> TargetSelector:
        return TargetSelector(
            classes=("legacy", "modern", "target"),
            target_class="target",
            mean=np.zeros(2),
            scale=np.ones(2),
            coef=np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
            intercept=np.zeros(3),
            high_threshold=0.9,
            low_threshold=0.5,
        )

    def _auto_detector(self) -> SystemDetector:
        return SystemDetector(
            _legacy_bundle("legacy-test"),
            _modern_bundle(),
            _legacy_bundle("specialist-test"),
            _router_bundle(),
            _calibration(),
            target_selector=self._selector(),
            registered_target_profile=self._profile("modern_clip"),
        )

    def test_auto_selector_target_route(self):
        detector = self._auto_detector()
        result = detector.predict_features(
            np.array([[3.0, 0.0]]),
            np.array([[0.0, 0.0]]),
            width=1024,
            height=1024,
        )
        self.assertEqual(result["route"], "target_profile")
        self.assertEqual(result["route_reason"], "selector_target")
        self.assertGreater(result["selector_probability"], 0.9)
        self.assertEqual(
            result["branch_versions"]["target_selector"], "target-selector-v1"
        )
        self.assertEqual(result["target_selector"]["selector_version"], "target-selector-v1")
        self.assertEqual(result["decision"], "ai")

    def test_auto_selector_uncertain_band_abstains(self):
        detector = self._auto_detector()
        result = detector.predict_features(
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 0.0]]),
            width=1024,
            height=1024,
        )
        self.assertEqual(result["route"], "target_uncertain")
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["abstain_reason"], "target_domain_uncertain")
        self.assertGreaterEqual(result["selector_probability"], 0.5)
        self.assertLess(result["selector_probability"], 0.9)

    def test_auto_selector_other_domain_uses_router(self):
        detector = self._auto_detector()
        result = detector.predict_features(
            np.array([[-3.0, 0.0]]),
            np.array([[0.0, 0.0]]),
            width=1024,
            height=1024,
        )
        self.assertEqual(result["route"], "legacy")
        self.assertLess(result["selector_probability"], 0.5)

    def test_requires_selector_and_profile_together(self):
        with self.assertRaises(ValueError):
            SystemDetector(
                _legacy_bundle("legacy-test"),
                _modern_bundle(),
                _legacy_bundle("specialist-test"),
                _router_bundle(),
                _calibration(),
                target_selector=self._selector(),
            )

    def test_target_profile_rejects_unknown_branch(self):
        with self.assertRaises(ValueError):
            self.detector.predict_features(
                np.array([[0.0, 0.0]]),
                np.array([[0.0, 0.0]]),
                width=1024,
                height=1024,
                target_profile=self._profile("not-a-branch"),
            )


if __name__ == "__main__":
    unittest.main()
