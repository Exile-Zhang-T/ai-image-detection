import sys
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


class RoutingTests(unittest.TestCase):
    def test_routes_only_evidence_supported_small_inputs(self):
        from aidetect.routing import route_model

        self.assertEqual(route_model(32, 32), "cifake32-specialist")
        self.assertEqual(route_model(33, 32), "general")
        self.assertEqual(route_model(512, 512), "general")

    def test_rejects_invalid_dimensions(self):
        from aidetect.routing import route_model

        with self.assertRaises(ValueError):
            route_model(0, 32)


if __name__ == "__main__":
    unittest.main()
