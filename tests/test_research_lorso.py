import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO / "research" / "wildfake" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))


class LORSOProtocolTests(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location(
            "eval_wildfake",
            SCRIPT_DIR / "eval_wildfake.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_heldout_real_source_is_excluded_from_train_and_validation(self):
        try:
            module = self._module()
        except (ImportError, AttributeError) as exc:
            self.fail(f"WildFake evaluator is incomplete: {exc}")

        # This evaluator uses 1=fake and 0=real.
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        groups = np.array(["fake_a", "fake_b", "source_a", "source_b"])
        indices = np.arange(4)
        train, val, test = module.real_source_masks(
            y,
            groups,
            indices,
            indices,
            indices,
            "source_a",
        )
        self.assertEqual(train.tolist(), [True, True, False, True])
        self.assertEqual(val.tolist(), [True, True, False, True])
        self.assertEqual(test.tolist(), [True, True, True, False])

    def test_lorso_runs_exactly_the_requested_number_of_seeds(self):
        try:
            module = self._module()
        except (ImportError, AttributeError) as exc:
            self.fail(f"WildFake evaluator is incomplete: {exc}")
        try:
            results = module.evaluate_lorso
        except AttributeError as exc:
            self.fail(f"evaluate_lorso is missing: {exc}")

        rng = np.random.RandomState(0)
        fake_groups = ["f0", "f1"]
        real_groups = ["r0", "r1"]
        groups = np.repeat(fake_groups + real_groups, 20)
        conditions = np.tile(np.repeat(["jpeg", "png"], 10), 4)
        y = np.concatenate(
            [
                np.ones(40, dtype=np.int64),
                np.zeros(40, dtype=np.int64),
            ]
        )
        x = rng.normal(size=(80, 4))
        x[:40, 0] += 1.0
        result = results(x, y, groups, conditions, seeds=3)
        for source in real_groups:
            self.assertEqual(len(result[source]["auroc"]["values"]), 3)


if __name__ == "__main__":
    unittest.main()
