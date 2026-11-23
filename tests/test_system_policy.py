import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.system import LegacyCalibration, ModernProbe, binary_decision  # noqa: E402


class DecisionTests(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertEqual(binary_decision(0.5, 0.5), "real")
        self.assertEqual(binary_decision(0.5001, 0.5), "ai")

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            binary_decision(float("nan"), 0.5)


class LegacyCalibrationTests(unittest.TestCase):
    def test_identity_temperature_preserves_score(self):
        calibration = LegacyCalibration(
            {
                "temperature": np.array(1.0),
                "threshold_raw": np.array(0.8),
                "threshold_calibrated": np.array(0.8),
            }
        )
        self.assertAlmostEqual(calibration.calibrated_probability(0.8), 0.8, places=7)

    def test_rejects_non_positive_temperature(self):
        with self.assertRaises(ValueError):
            LegacyCalibration(
                {
                    "temperature": np.array(0.0),
                    "threshold_raw": np.array(0.8),
                    "threshold_calibrated": np.array(0.8),
                }
            )


class ModernProbeTests(unittest.TestCase):
    def _bundle(self):
        return {
            "mean": np.array([0.0, 0.0]),
            "scale": np.array([1.0, 1.0]),
            "coef": np.array([1.0, 0.0]),
            "intercept": np.array(0.0),
            "threshold": np.array(0.5),
            "temperature": np.array(1.0),
            "calibrated_threshold": np.array(0.5),
            "model_version": np.array("modern-test"),
        }

    def test_raw_and_calibrated_scores(self):
        probe = ModernProbe(self._bundle())
        raw = probe.raw_score(np.array([[0.0, 0.0]]))
        self.assertAlmostEqual(raw, 0.5, places=7)
        self.assertAlmostEqual(probe.calibrated_probability(np.array([[0.0, 0.0]])), 0.5, places=7)

    def test_rejects_zero_scale(self):
        bundle = self._bundle()
        bundle["scale"] = np.array([0.0, 1.0])
        with self.assertRaises(ValueError):
            ModernProbe(bundle)


if __name__ == "__main__":
    unittest.main()
