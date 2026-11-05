"""Synthetic CLI contract tests; no dataset, model, or feature cache required."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_cache_identity.py"


def sidecar(cache_id="clip"):
    return {
        "schema_version": 1,
        "cache_id": cache_id,
        "cache_sha256": "a" * 64,
        "feature_key": "l10" if cache_id == "clip" else "mean_tokens",
        "feature_rows": 3,
        "model_id": "synthetic/" + cache_id,
        "model_revision": "b" * 40,
        "preprocessing_id": "canon128-jpeg90" if cache_id == "clip" else "native",
        "protocol_id": "synthetic-fixed-source-v1",
        "rows": [
            {
                "dataset_id": "synthetic/test",
                "dataset_revision": "c" * 40,
                "shard": "shard-0",
                "source_row_id": str(i),
                "parent_image_id": "sha256:" + str(i + 1) * 64,
                "raw_sha256": str(i + 1) * 64,
                "condition": "original",
                "source": "real-domain" if i == 0 else "fake-generator",
                "label": 0 if i == 0 else 1,
                "split": ("train", "validation", "test")[i],
                "seed": 0,
                "fold": "fixed-source",
                "feature_row_index": i,
            }
            for i in range(3)
        ],
    }


class CacheIdentityTests(unittest.TestCase):
    def run_audit(self, left, right):
        # Keep synthetic scratch inside the workspace, independent of host TEMP ACLs.
        scratch = SCRIPT.parents[1] / "experiments"
        with tempfile.TemporaryDirectory(prefix="jc-identity-", dir=scratch) as directory:
            paths = [Path(directory) / name for name in ("clip.json", "dino.json")]
            for path, value in zip(paths, (left, right)):
                path.write_text(json.dumps(value), encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(SCRIPT), *map(str, paths)],
                capture_output=True, text=True, encoding="utf-8", timeout=10,
            )
            return run

    def test_aligned_declared_rows_allow_distinct_branch_preprocessing(self):
        # Rejecting deliberate preprocessing differences would break valid fusion.
        run = self.run_audit(sidecar(), sidecar("dino"))
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["status"], "SIDECARS_ALIGNED")
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["scope"], "declared_metadata_only")
        self.assertFalse(report["feature_bytes_verified"])

    def assert_rejected(self, left, right, code):
        run = self.run_audit(left, right)
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["status"], "REJECTED")
        self.assertIn(code, [issue["code"] for issue in report["issues"]])
        self.assertFalse(report["feature_bytes_verified"])

    def test_equal_length_permutation_is_not_row_alignment(self):
        right = sidecar("dino")
        right["rows"] = [right["rows"][2], right["rows"][0], right["rows"][1]]
        for i, row in enumerate(right["rows"]):
            row["feature_row_index"] = i
        self.assert_rejected(sidecar(), right, "row_order")

    def test_missing_middle_row_is_not_silently_trimmed(self):
        right = sidecar("dino")
        right["rows"].pop(1)
        right["feature_rows"] = 2
        right["rows"][1]["feature_row_index"] = 1
        self.assert_rejected(sidecar(), right, "identity_set")

    def test_missing_tail_row_is_not_silently_truncated(self):
        right = sidecar("dino")
        right["rows"].pop()
        right["feature_rows"] = 2
        self.assert_rejected(sidecar(), right, "identity_set")

    def test_declared_feature_count_must_match_sidecar(self):
        right = sidecar("dino")
        right["rows"].pop()
        self.assert_rejected(sidecar(), right, "schema")

    def test_duplicate_identity_rejected_even_with_unique_row_indices(self):
        right = sidecar("dino")
        right["rows"][1] = dict(right["rows"][0], feature_row_index=1)
        self.assert_rejected(sidecar(), right, "duplicate_identity")

    def test_feature_indices_must_be_contiguous_and_match_file_order(self):
        right = sidecar("dino")
        right["rows"][1]["feature_row_index"] = 0
        self.assert_rejected(sidecar(), right, "schema")

    def test_missing_row_fields_reject_instead_of_vacuous_pass(self):
        for field in sidecar()["rows"][0]:
            with self.subTest(field=field):
                right = sidecar("dino")
                del right["rows"][0][field]
                self.assert_rejected(sidecar(), right, "schema")

    def test_missing_top_fields_reject(self):
        for field in sidecar():
            with self.subTest(field=field):
                right = sidecar("dino")
                del right[field]
                self.assert_rejected(sidecar(), right, "schema")

    def test_immutable_revision_and_variant_condition_bind_identity(self):
        for field, value in (("dataset_revision", "d" * 40), ("shard", "other"),
                             ("source_row_id", "other"), ("condition", "jpeg70")):
            with self.subTest(field=field):
                right = sidecar("dino")
                right["rows"][1][field] = value
                self.assert_rejected(sidecar(), right, "identity_set")

    def test_joined_rows_require_identical_semantics(self):
        for field, value in (("label", 0), ("parent_image_id", "sha256:" + "d" * 64),
                             ("raw_sha256", "e" * 64), ("source", "other"),
                             ("split", "calibration"), ("seed", 1), ("fold", "other")):
            with self.subTest(field=field):
                right = sidecar("dino")
                if field in ("seed", "fold"):
                    for row in right["rows"]:
                        row[field] = value
                else:
                    right["rows"][1][field] = value
                self.assert_rejected(sidecar(), right, "row_metadata")

    def test_parent_variants_cannot_cross_partitions(self):
        left, right = sidecar(), sidecar("dino")
        for manifest in (left, right):
            manifest["rows"][1]["parent_image_id"] = manifest["rows"][0]["parent_image_id"]
        self.assert_rejected(left, right, "parent_split")

    def test_same_parent_variants_in_one_partition_are_allowed(self):
        left, right = sidecar(), sidecar("dino")
        for manifest in (left, right):
            manifest["rows"][1]["parent_image_id"] = manifest["rows"][0]["parent_image_id"]
            manifest["rows"][1]["split"] = "train"
            manifest["rows"][1]["condition"] = "jpeg70"
            manifest["rows"][1]["label"] = 0
            manifest["rows"][1]["source"] = "real-domain"
        run = self.run_audit(left, right)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_protocols_cannot_be_cross_joined(self):
        right = sidecar("dino")
        right["protocol_id"] = "other-protocol"
        self.assert_rejected(sidecar(), right, "protocol")

    def test_one_sidecar_cannot_mix_seed_or_fold_assignments(self):
        for field, value in (("seed", 1), ("fold", "other")):
            with self.subTest(field=field):
                left, right = sidecar(), sidecar("dino")
                left["rows"][1][field] = right["rows"][1][field] = value
                self.assert_rejected(left, right, "schema")

    def test_parent_variants_cannot_disagree_on_label_or_source(self):
        for field, value in (("label", 1), ("source", "other-domain")):
            with self.subTest(field=field):
                left, right = sidecar(), sidecar("dino")
                for manifest in (left, right):
                    row = manifest["rows"][1]
                    row.update(parent_image_id=manifest["rows"][0]["parent_image_id"],
                               split="train", label=0, source="real-domain")
                    row[field] = value
                self.assert_rejected(left, right, "parent_metadata")

    def test_nonobject_row_rejected(self):
        right = sidecar("dino")
        right["rows"][0] = None
        self.assert_rejected(sidecar(), right, "schema")

    def test_invalid_top_and_row_types_reject_cleanly(self):
        for field, value in (("schema_version", True), ("feature_rows", True),
                             ("cache_sha256", "bad"), ("rows", []), ("rows", "bad"),
                             ("model_revision", "main"), ("preprocessing_id", "")):
            with self.subTest(top=field, value=value):
                right = sidecar("dino")
                right[field] = value
                self.assert_rejected(sidecar(), right, "schema")
        for field, value in (("seed", True), ("seed", -1), ("label", True),
                             ("label", 2), ("feature_row_index", True),
                             ("split", "unknown"), ("dataset_revision", "main"),
                             ("parent_image_id", "unknown"), ("raw_sha256", "bad")):
            with self.subTest(row=field, value=value):
                right = sidecar("dino")
                right["rows"][0][field] = value
                self.assert_rejected(sidecar(), right, "schema")
        self.assert_rejected(sidecar(), [], "schema")

    def test_malformed_json_reports_input_error(self):
        with tempfile.TemporaryDirectory(prefix="jc-identity-", dir=SCRIPT.parents[1] / "experiments") as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{", encoding="utf-8")
            run = subprocess.run([sys.executable, str(SCRIPT), str(path), str(path)],
                                 capture_output=True, text=True, encoding="utf-8", timeout=10)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(json.loads(run.stdout)["issues"][0]["code"], "input")

    def test_missing_file_reports_input_error(self):
        missing = SCRIPT.parents[1] / "experiments" / "jc-nonexistent-sidecar.json"
        self.assertFalse(missing.exists())
        run = subprocess.run([sys.executable, str(SCRIPT), str(missing), str(missing)],
                             capture_output=True, text=True, encoding="utf-8", timeout=10)
        self.assertEqual(run.returncode, 2)
        self.assertEqual(json.loads(run.stdout)["issues"][0]["code"], "input")


if __name__ == "__main__":
    unittest.main()
