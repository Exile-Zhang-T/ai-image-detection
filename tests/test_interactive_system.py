"""Invariant and HTTP tests for YR's interactive evaluation system.

Fake inference is used only in these tests, never by the application server.
"""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aidetect.eval.test_system import analyze, binary_metrics, decode_image, transform, validate_rows
from test_system import Lab, handler_for


def rows(scores=(0.1, 0.8, 0.8, 0.9), labels=(0, 0, 1, 1)):
    return [{"sample_id": str(i), "model_score": score, "label": label,
             "condition": "clean", "split": "test", "group": "mixed", "model_version": "test"}
            for i, (score, label) in enumerate(zip(scores, labels))]


def encoded_image(color="blue"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class EvaluationTests(unittest.TestCase):
    def test_tied_auc_and_strict_threshold(self):
        metrics = binary_metrics(rows(), 0.8)
        self.assertEqual(metrics["auroc"], 0.875)
        self.assertEqual(metrics["confusion"], {"tn": 2, "fp": 0, "fn": 1, "tp": 1})
        self.assertEqual(metrics["tpr"], 0.5)

    def test_roc_auc_matches_pairwise_reference(self):
        rng = np.random.default_rng(123)
        for _ in range(20):
            scores = rng.integers(0, 10, 40)/10
            labels = np.array([0, 1]*20)
            positive, negative = scores[labels == 1], scores[labels == 0]
            expected = float(np.mean((positive[:, None] > negative) + 0.5*(positive[:, None] == negative)))
            self.assertAlmostEqual(binary_metrics(rows(scores, labels), 0.5)["auroc"], expected)

    def test_single_class_and_unlabeled_metrics_are_not_invented(self):
        self.assertIsNone(binary_metrics(rows((0.2, 0.7), (0, 0)), 0.5)["auroc"])
        self.assertIsNone(binary_metrics(rows((0.2,), (1,)), 0.5)["fpr"])
        result = binary_metrics(rows((0.2,), (None,)), 0.5)
        self.assertEqual(result["labeled"], 0)
        self.assertIsNone(result["ece"])

    def test_ece_includes_score_one_and_brier(self):
        m = binary_metrics(rows((0, 1), (0, 1)), 0.5)
        self.assertEqual(m["ece"], 0)
        self.assertEqual(m["brier"], 0)
        self.assertEqual(sum(b["n"] for b in m["reliability"]), 2)

    def test_rejects_duplicate_leakage_labels_and_mixed_versions(self):
        base = rows()[0]
        cases = [[base, base], [base, {**base, "condition": "jpeg70", "split": "train"}],
                 [base, {**base, "condition": "jpeg70", "label": 1}],
                 [base, {**base, "sample_id": "other", "model_version": "other"}]]
        for case in cases:
            with self.assertRaises(ValueError):
                validate_rows(case)
        for score in (float("nan"), float("inf"), -1, 2):
            with self.assertRaises(ValueError):
                validate_rows([{**base, "model_score": score}])

    def test_conditions_and_splits_are_never_pooled(self):
        clean = rows((0.1, 0.9), (0, 1))
        corrupt = [{**r, "condition": "jpeg70", "model_score": 1-r["model_score"]} for r in clean]
        validation = [{**r, "sample_id": "v"+r["sample_id"], "split": "validation"} for r in clean]
        result = analyze(clean+corrupt+validation, 0.5)
        self.assertEqual(result["metrics"]["labeled"], 2)
        self.assertEqual(result["metrics"]["auroc"], 1)
        self.assertEqual(result["conditions"][1]["auroc"], 0)

    def test_selective_preserves_all_margin_ties(self):
        m = binary_metrics(rows((0.25, 0.75, 0.25, 0.75)), 0.5)
        self.assertTrue(all(point["coverage"] == 1 for point in m["selective"]))

    def test_corruptions_preserve_size_and_repeat_seed(self):
        image, _ = decode_image(encoded_image())
        for c in ("clean", "jpeg70", "resize25", "blur30", "noise05"):
            output = transform(image, c, 42)
            self.assertEqual(output.size, image.size)
            self.assertEqual(output.mode, "RGB")
        np.testing.assert_array_equal(transform(image, "noise05", 42), transform(image, "noise05", 42))
        self.assertFalse(np.array_equal(transform(image, "noise05", 42), transform(image, "noise05", 43)))
        with self.assertRaises(ValueError):
            decode_image(base64.b64encode(b"not an image").decode())
        with self.assertRaises(ValueError):
            transform(image, "unknown")


class FakeDetector:
    def predict(self, path):
        with Image.open(path) as image:
            score = float(np.asarray(image).mean()/255)
        return {"model_score": score, "prediction": "ai" if score > 0.8605600703803945 else "real",
                "threshold": 0.8605600703803945, "model_version": "wildfake-clipdino-mean-latefusion-v1",
                "calibrated_probability": None}


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.lab = Lab(output=Path(self.temp.name), detector=FakeDetector())
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.lab))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.lab.executor.shutdown(wait=True)
        self.temp.cleanup()

    def request(self, path, payload=None, token=True, origin=None):
        headers = {}
        if token:
            headers["X-Lab-Token"] = self.lab.token
        if origin:
            headers["Origin"] = origin
        data = json.dumps(payload).encode() if payload is not None else None
        return urlopen(Request(self.base+path, data=data, headers=headers), timeout=10)

    def finished(self, job_id):
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            result = self.lab.snapshot(job_id)
            if result["status"] not in {"queued", "running", "cancelling"}:
                return result
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_same_origin_and_request_token_required(self):
        for token, origin in [(False, None), (True, "https://example.com")]:
            with self.assertRaises(HTTPError) as exc:
                self.request("/api/analyze", {"rows": rows()}, token=token, origin=origin)
            self.assertEqual(exc.exception.code, 403)

    def test_static_and_path_traversal(self):
        with self.request("/") as response:
            self.assertIn(b"Detection Lab", response.read())
            self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        with self.assertRaises(HTTPError) as exc:
            self.request("/../requirements.txt")
        self.assertEqual(exc.exception.code, 404)

    def test_job_saves_identity_config_and_real_pipeline_contract(self):
        payload = {"images": [{"name": "image.png", "data": encoded_image(), "label": "real"}],
                   "conditions": ["jpeg70"], "seed": 7}
        with self.request("/api/jobs", payload) as response:
            job_id = json.load(response)["id"]
        deadline = time.monotonic()+10
        while time.monotonic()<deadline:
            job = self.lab.snapshot(job_id)
            if job["status"] in {"completed", "failed", "partial"}:
                break
            time.sleep(0.02)
        self.lab.executor.shutdown(wait=True)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(len(job["rows"]), 2)
        self.assertEqual(job["rows"][0]["sample_id"], job["rows"][1]["sample_id"])
        saved = json.loads((Path(self.temp.name)/job_id/"results.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["seed"], 7)
        self.assertEqual(saved["conditions"], ["clean", "jpeg70"])
        self.assertEqual(len(saved["model_sha256"]), 64)

    def test_duplicate_upload_and_invalid_analysis_fail_explicitly(self):
        image = {"name": "x.png", "data": encoded_image()}
        for path, payload in [("/api/jobs", {"images": [image, image]}),
                              ("/api/analyze", {"rows": rows(), "threshold": -1})]:
            with self.assertRaises(HTTPError) as exc:
                self.request(path, payload)
            self.assertEqual(exc.exception.code, 400)

    def test_export_persists_downloadable_content_and_rejects_traversal(self):
        with self.request("/api/export", {"name": "test.csv", "content": "label,score\nreal,0.1\n"}) as response:
            result = json.load(response)
        self.assertEqual(Path(result["path"]).read_text(), "label,score\nreal,0.1\n")
        with self.request(result["url"]) as response:
            self.assertIn("attachment", response.headers["Content-Disposition"])
            self.assertIn(b"real,0.1", response.read())
        with self.assertRaises(HTTPError) as exc:
            self.request("/api/export", {"name": "../escape.json", "content": "{}"})
        self.assertEqual(exc.exception.code, 400)

    def test_missing_model_is_explicit_failure_without_fake_scores(self):
        class Unavailable:
            def _load_models(self):
                raise RuntimeError("weights unavailable")
        self.lab.detector = Unavailable()
        result = self.lab.submit({"images": [{"name": "x.png", "data": encoded_image()}]})
        job = self.finished(result["id"])
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["rows"], [])
        self.assertIn("weights unavailable", job["errors"][0]["error"])
        self.assertIsNone(self.lab.detector)

    def test_reference_score_drift_is_reported_without_changing_score(self):
        raw = (ROOT / "tests/fixtures/real_imagenet_sample.png").read_bytes()
        result = self.lab.submit({"images": [{"name": "reference.png", "data": base64.b64encode(raw).decode(), "label": "real"}]})
        job = self.finished(result["id"])
        reference = job["reference_checks"][0]
        self.assertFalse(reference["score_match"])
        self.assertEqual(reference["observed_score"], job["rows"][0]["model_score"])
        self.assertEqual(reference["tolerance"], 0.0005)

    def test_cancel_keeps_completed_rows_and_stops_remaining_conditions(self):
        started, release = threading.Event(), threading.Event()
        class BlockingDetector(FakeDetector):
            def predict(self, path):
                started.set()
                release.wait(5)
                return super().predict(path)
        self.lab.detector = BlockingDetector()
        result = self.lab.submit({"images": [{"name": "x.png", "data": encoded_image()}], "conditions": ["clean", "jpeg70"]})
        try:
            self.assertTrue(started.wait(5))
            with self.request("/api/cancel", {"id": result["id"]}) as response:
                self.assertEqual(response.status, 200)
        finally:
            release.set()
        job = self.finished(result["id"])
        self.assertEqual(job["status"], "cancelled")
        self.assertEqual(job["done"], 1)
        self.assertEqual(len(job["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
