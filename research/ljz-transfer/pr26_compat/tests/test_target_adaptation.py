import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.adaptation import (  # noqa: E402
    TargetProfile,
    TargetSelector,
    evaluate_profile,
    fit_target_profile,
    fit_target_selector,
    load_profile,
    save_profile,
)


class TargetAdaptationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.labels = np.repeat([0, 1], 100)
        self.scores = {
            "legacy": np.r_[rng.normal(0.5, 0.2, 100), rng.normal(0.6, 0.2, 100)].clip(1e-4, 1 - 1e-4),
            "modern": np.r_[rng.normal(0.2, 0.1, 100), rng.normal(0.8, 0.1, 100)].clip(1e-4, 1 - 1e-4),
        }

    def test_selects_best_branch_and_calibrates(self):
        profile = fit_target_profile("synthetic", self.scores, self.labels, target_fpr=0.05)
        self.assertEqual(profile.branch, "modern")
        self.assertGreater(profile.platt_slope, 0)
        self.assertTrue(0 < profile.threshold_raw < 1)
        self.assertTrue(0 < profile.threshold_calibrated < 1)
        self.assertEqual(profile.n_real, 100)
        self.assertEqual(profile.n_fake, 100)
        self.assertGreater(profile.adaptation_auroc, 0.8)

    def test_apply_returns_decision_contract(self):
        profile = fit_target_profile("synthetic", self.scores, self.labels)
        result = profile.apply(0.9)
        self.assertEqual(result["decision"], "ai")
        self.assertEqual(result["target_profile"], "synthetic")
        self.assertIn("calibrated_probability", result)
        self.assertEqual(profile.apply(0.0)["decision"], "real")

    def test_rejects_one_class_labels(self):
        with self.assertRaises(ValueError):
            fit_target_profile("broken", {"modern": np.linspace(0, 1, 10)}, np.zeros(10, dtype=int))

    def test_rejects_length_mismatch(self):
        with self.assertRaises(ValueError):
            fit_target_profile("broken", {"modern": np.linspace(0, 1, 10)}, np.repeat([0, 1], 6))

    def test_save_load_round_trip(self):
        profile = fit_target_profile("synthetic", self.scores, self.labels)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_profile(path, profile)
            restored = load_profile(path)
        self.assertEqual(restored, profile)
        self.assertAlmostEqual(
            restored.calibrated_probability(0.7), profile.calibrated_probability(0.7)
        )

    def test_evaluate_profile_reports_target_operating_point(self):
        profile = fit_target_profile("synthetic", self.scores, self.labels, target_fpr=0.05)
        metrics = evaluate_profile(profile, self.scores["modern"], self.labels)
        self.assertEqual(metrics["n"], 200)
        self.assertGreater(metrics["auroc"], 0.8)
        self.assertIn("tpr_at_adapted_threshold", metrics)
        self.assertIn("fpr_at_adapted_threshold", metrics)
        self.assertIn("ece_calibrated", metrics)

    def test_target_selector_fit_and_round_trip(self):
        rng = np.random.RandomState(1)
        blocks = {
            "legacy": rng.normal([-3, 0], 0.3, (100, 2)),
            "modern": rng.normal([0, 3], 0.3, (100, 2)),
            "target": rng.normal([3, 0], 0.3, (100, 2)),
        }
        selector = fit_target_selector(blocks, c_value=0.1)
        self.assertEqual(selector.classes, ("legacy", "modern", "target"))
        self.assertEqual(selector.choose(np.array([[3.0, 0.0]])), "target")
        self.assertEqual(selector.choose(np.array([[-3.0, 0.0]])), "other")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selector.npz"
            selector.save(path)
            restored = TargetSelector.load(path)
        self.assertEqual(restored.classes, selector.classes)
        self.assertEqual(restored.target_class, selector.target_class)
        self.assertEqual(restored.high_threshold, selector.high_threshold)
        self.assertEqual(restored.selector_version, selector.selector_version)
        np.testing.assert_array_equal(restored.mean, selector.mean)
        np.testing.assert_array_equal(restored.coef, selector.coef)

    def test_target_selector_uncertain_band(self):
        selector = TargetSelector(
            classes=("legacy", "modern", "target"),
            target_class="target",
            mean=np.zeros(2),
            scale=np.ones(2),
            coef=np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
            intercept=np.zeros(3),
            high_threshold=0.9,
            low_threshold=0.5,
        )
        self.assertEqual(selector.choose(np.array([[3.0, 0.0]])), "target")
        self.assertEqual(selector.choose(np.array([[0.0, 0.0]])), "other")
        self.assertEqual(selector.choose(np.array([[1.0, 0.0]])), "uncertain")

    def test_target_selector_rejects_invalid_scale(self):
        with self.assertRaises(ValueError):
            TargetSelector(
                classes=("legacy", "target"),
                target_class="target",
                mean=np.zeros(2),
                scale=np.array([1.0, 0.0]),
                coef=np.zeros((2, 2)),
                intercept=np.zeros(2),
            )

    def test_target_selector_rejects_missing_target_block(self):
        with self.assertRaises(ValueError):
            fit_target_selector({"legacy": np.zeros((5, 2)), "modern": np.ones((5, 2))})

    def test_target_selector_rejects_bad_thresholds(self):
        with self.assertRaises(ValueError):
            TargetSelector(
                classes=("legacy", "target"),
                target_class="target",
                mean=np.zeros(2),
                scale=np.ones(2),
                coef=np.zeros((2, 2)),
                intercept=np.zeros(2),
                high_threshold=0.5,
                low_threshold=0.9,
            )

    def test_rejects_inverted_or_zero_slope_on_load(self):
        profile = fit_target_profile("synthetic", self.scores, self.labels)
        payload = profile.to_dict()
        payload["platt_slope"] = 0.0
        with self.assertRaises(ValueError):
            TargetProfile.from_dict(payload)


if __name__ == "__main__":
    unittest.main()

