import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.system import DomainRouter, RouteDecision  # noqa: E402


def router_bundle(low=-1.0, high=1.0) -> dict:
    return {
        "mean": np.array([0.0, 0.0]),
        "scale": np.array([1.0, 1.0]),
        "coef": np.array([1.0, 0.0]),
        "intercept": np.array(0.0),
        "low_logit": np.array(low),
        "high_logit": np.array(high),
        "temperature": np.array(1.0),
        "model_version": np.array("router-test"),
    }


class DomainRouterTests(unittest.TestCase):
    def test_routes_below_band_to_legacy(self):
        router = DomainRouter(router_bundle())
        result = router.route(np.array([[-2.0, 0.0]]))
        self.assertIsInstance(result, RouteDecision)
        self.assertEqual(result.route, "legacy")

    def test_routes_inside_band_to_unknown(self):
        router = DomainRouter(router_bundle())
        self.assertEqual(router.route(np.array([[0.0, 0.0]])).route, "unknown")

    def test_routes_above_band_to_modern(self):
        router = DomainRouter(router_bundle())
        self.assertEqual(router.route(np.array([[2.0, 0.0]])).route, "modern")

    def test_rejects_inverted_band(self):
        with self.assertRaises(ValueError):
            DomainRouter(router_bundle(low=1.0, high=-1.0))

    def test_rejects_missing_fields(self):
        bundle = router_bundle()
        del bundle["coef"]
        with self.assertRaises(ValueError):
            DomainRouter(bundle)

    def test_probability_is_bounded(self):
        router = DomainRouter(router_bundle())
        probability = router.probability_modern(np.array([[100.0, 0.0]]))
        self.assertGreater(probability, 0.99)
        self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
