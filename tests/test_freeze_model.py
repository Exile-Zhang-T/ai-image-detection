import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


class FreezeModelTests(unittest.TestCase):
    def test_late_fusion_bundle_has_valid_arrays_and_threshold(self):
        try:
            from aidetect.freeze import train_late_fusion
            from aidetect.inference import late_fusion_score
        except (ImportError, AttributeError) as exc:
            self.fail(f"freeze/inference API is incomplete: {exc}")

        clip_train = np.array([[-3.0], [-2.0], [-1.5], [1.5], [2.0], [3.0]])
        dino_train = np.array([[-2.5], [-2.0], [-1.0], [1.0], [2.0], [2.5]])
        y_train = np.array([0, 0, 0, 1, 1, 1])
        clip_val = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        dino_val = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y_val = np.array([0, 0, 1, 1])

        bundle = train_late_fusion(
            clip_train,
            dino_train,
            y_train,
            clip_val,
            dino_val,
            y_val,
            model_version="test-v1",
            threshold_quantile=0.99,
            random_state=0,
        )

        scores = late_fusion_score(bundle, clip_val, dino_val)
        expected_threshold = float(np.quantile(scores[y_val == 0], 0.99))
        self.assertEqual(scores.shape, (4,))
        self.assertAlmostEqual(
            float(np.asarray(bundle["threshold"]).reshape(())),
            expected_threshold,
            places=7,
        )
        self.assertEqual(bundle["label_map"].tolist(), ["real", "ai"])

    def test_split_is_group_condition_stratified_and_disjoint(self):
        try:
            from aidetect.freeze import stratified_group_condition_split
        except (ImportError, AttributeError) as exc:
            self.fail(f"stratified_group_condition_split is missing: {exc}")

        groups = np.array(["a"] * 20 + ["b"] * 20)
        conditions = np.array(["jpeg", "png"] * 20)
        train, val, test = stratified_group_condition_split(groups, conditions, seed=0)
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))
        self.assertEqual(len(train) + len(val) + len(test), 40)
        for group in ("a", "b"):
            for condition in ("jpeg", "png"):
                sources = [
                    train,
                    val,
                    test,
                ]
                self.assertTrue(
                    all(
                        np.any(
                            (groups[idx] == group) & (conditions[idx] == condition)
                        )
                        for idx in sources
                    )
                )

    def test_export_from_aligned_caches_writes_loadable_bundle_and_report(self):
        try:
            from aidetect.freeze import build_bundle_from_caches
            from aidetect.inference import load_model_bundle
        except (ImportError, AttributeError) as exc:
            self.fail(f"bundle export API is incomplete: {exc}")

        n = 80
        cache_real = (np.arange(n) % 5 == 0).astype(np.int64)
        ai = 1 - cache_real
        groups = np.where(np.arange(n) < n // 2, "A", "B")
        conditions = np.where(np.arange(n) % 2 == 0, "jpeg", "png")
        clip = np.c_[
            ai * 2.0 + np.linspace(-0.1, 0.1, n),
            (1 - ai) * -1.5 + np.linspace(0.1, -0.1, n),
        ].astype(np.float32)
        dino = np.c_[
            ai * 1.8 + np.linspace(-0.1, 0.1, n),
            (1 - ai) * -1.2 + np.linspace(0.1, -0.1, n),
        ].astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_path = root / "clip.npz"
            dino_path = root / "dino.npz"
            model_path = root / "model.npz"
            report_path = root / "report.json"
            np.savez_compressed(
                clip_path,
                l10=clip,
                y=cache_real,
                group=groups.astype(str),
                condition=conditions.astype(str),
            )
            np.savez_compressed(
                dino_path,
                mean_tokens=dino,
                index=np.arange(n, dtype=np.int64),
                y=cache_real,
                group=groups.astype(str),
                condition=conditions.astype(str),
            )

            report = build_bundle_from_caches(
                clip_path,
                dino_path,
                model_path,
                report_path,
                model_version="test-cache-v1",
                feature_cache_dataset_id="owner/private-features",
                random_state=0,
            )
            bundle = load_model_bundle(model_path)
            self.assertTrue(model_path.exists())
            self.assertTrue(report_path.exists())
            self.assertEqual(report["model_version"], "test-cache-v1")
            self.assertEqual(
                report["data"]["feature_cache_dataset_id"],
                "owner/private-features",
            )
            self.assertEqual(report["data"]["clip_cache"], "clip.npz")
            self.assertEqual(report["data"]["dino_cache"], "dino.npz")
            self.assertEqual(report["data"]["fake"], int(np.sum(ai)))
            self.assertEqual(report["data"]["real"], int(np.sum(cache_real)))
            self.assertEqual(report["label_mapping"], {"0": "real", "1": "ai"})
            self.assertEqual(np.asarray(bundle["clip_coef"]).shape, (2,))
            self.assertEqual(np.asarray(bundle["dino_coef"]).shape, (2,))
            self.assertGreaterEqual(report["test"]["auroc"], 0.9)

    def test_export_reorders_permuted_dino_rows_by_index(self):
        try:
            from aidetect.freeze import build_bundle_from_caches
        except (ImportError, AttributeError) as exc:
            self.fail(f"bundle export API is incomplete: {exc}")

        n = 80
        cache_real = (np.arange(n) % 5 == 0).astype(np.int64)
        ai = 1 - cache_real
        groups = np.where(np.arange(n) < n // 2, "A", "B")
        conditions = np.where(np.arange(n) % 2 == 0, "jpeg", "png")
        clip = np.c_[ai * 2.0, (1 - ai) * -1.5].astype(np.float32)
        dino = np.c_[ai * 1.8, (1 - ai) * -1.2].astype(np.float32)
        order = np.random.RandomState(7).permutation(n)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_path = root / "clip.npz"
            dino_path = root / "dino.npz"
            model_path = root / "model.npz"
            report_path = root / "report.json"
            np.savez_compressed(
                clip_path,
                l10=clip,
                y=cache_real,
                group=groups.astype(str),
                condition=conditions.astype(str),
            )
            np.savez_compressed(
                dino_path,
                mean_tokens=dino[order],
                index=order,
                y=cache_real[order],
                group=groups[order].astype(str),
                condition=conditions[order].astype(str),
            )
            report = build_bundle_from_caches(
                clip_path,
                dino_path,
                model_path,
                report_path,
                model_version="permuted-v1",
                random_state=0,
            )

        self.assertGreaterEqual(report["test"]["auroc"], 0.9)
        self.assertEqual(report["data"]["dino_cache_rows"], n)


if __name__ == "__main__":
    unittest.main()
