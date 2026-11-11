import json
import os
import sys
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODEL = REPO / "artifacts" / "models" / "clipdino_mean_latefusion_v1.npz"


@unittest.skipUnless(
    os.environ.get("RUN_MODEL_INTEGRATION") == "1",
    "set RUN_MODEL_INTEGRATION=1 to run pretrained-model inference",
)
class ModelRunnerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aidetect.model_runner import FrozenDetector

        cls.detector = FrozenDetector(
            MODEL,
            allow_download=os.environ.get("HF_ALLOW_DOWNLOAD") == "1",
        )

    def test_fixture_scores_match_expected_with_tolerance(self):
        for expected_name in ("expected_real.json", "expected_ai.json"):
            with self.subTest(expected=expected_name):
                expected = json.loads(
                    (FIXTURES / expected_name).read_text(encoding="utf-8")
                )
                result = self.detector.predict(
                    FIXTURES / expected["sample"]
                )
                self.assertEqual(
                    result["prediction"], expected["expected_label"]
                )
                self.assertAlmostEqual(
                    result["model_score"],
                    expected["model_score"],
                    delta=expected["absolute_tolerance"],
                )


if __name__ == "__main__":
    unittest.main()
