import importlib.util
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SPEC = importlib.util.spec_from_file_location(
    "external_validation", REPO / "scripts" / "external_validation.py"
)
assert SPEC is not None and SPEC.loader is not None
external_validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(external_validation)


def image_record(path: str = "sample.jpg") -> dict:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buffer, format="JPEG")
    return {"bytes": buffer.getvalue(), "path": path}


class ExternalValidationTests(unittest.TestCase):
    def test_cifake_label_mapping_matches_dataset_card(self):
        fake = external_validation.decode_row(
            {"image": image_record(), "label": 0}, "cifake"
        )
        real = external_validation.decode_row(
            {"image": image_record("real.jpg"), "label": 1}, "cifake"
        )
        self.assertEqual(fake[1:4], (1, "CIFAKE/FAKE", "sample.jpg"))
        self.assertEqual(real[1:4], (0, "CIFAKE/REAL", "real.jpg"))

    def test_synthbuster_label_mapping_matches_dataset_card(self):
        fake = external_validation.decode_row(
            {
                "image": image_record(),
                "label": 1,
                "source": "dalle3",
                "image_id": "id-1",
            },
            "synthbuster",
        )
        real = external_validation.decode_row(
            {
                "image": image_record("real.jpg"),
                "label": 0,
                "source": "raise1k",
                "image_id": "id-2",
            },
            "synthbuster",
        )
        self.assertEqual(fake[1:4], (1, "dalle3", "id-1"))
        self.assertEqual(real[1:4], (0, "raise1k", "id-2"))

    def test_fixed_threshold_metrics_use_strict_greater_than(self):
        y_fake = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.8, 0.8, 0.9])
        metrics = external_validation.detection_metrics(
            y_fake,
            scores,
            threshold=0.8,
            bootstrap=0,
            seed=0,
        )
        self.assertEqual(
            metrics["fixed_threshold_confusion"],
            {
                "true_positive": 1,
                "false_positive": 0,
                "false_negative": 1,
                "true_negative": 2,
            },
        )
        self.assertEqual(metrics["fixed_threshold_tpr"], 0.5)
        self.assertEqual(metrics["fixed_threshold_fpr"], 0.0)

    def test_paired_control_scores_same_content_direction(self):
        y_fake = np.array([0, 1])
        sources = np.array(["raise1k", "generator"], dtype=object)
        image_ids = np.array(["same", "same"], dtype=object)
        scores = {"fusion": np.array([0.2, 0.9])}
        result = external_validation.paired_content_control(
            y_fake, sources, image_ids, scores
        )
        self.assertEqual(result["generator"]["fusion"]["paired_n"], 1)
        self.assertEqual(result["generator"]["fusion"]["paired_fake_wins"], 1.0)


if __name__ == "__main__":
    unittest.main()
