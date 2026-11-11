import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO / "research" / "wildfake" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))


class DiffusionEvalSplitTests(unittest.TestCase):
    def test_each_generator_appears_in_all_splits(self):
        try:
            spec = importlib.util.spec_from_file_location(
                "eval_wildfake_diffusion",
                SCRIPT_DIR / "eval_wildfake_diffusion.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except (ImportError, AttributeError) as exc:
            self.fail(f"diffusion evaluator is incomplete: {exc}")

        groups = np.repeat(np.array(["g0", "g1", "g2", "g3"]), 28)
        conditions = np.tile(np.repeat(np.array(["jpeg", "png"]), 14), 4)
        train, val, test = module.group_stratified_split(
            groups, conditions, seed=0
        )
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))
        for group in sorted(set(groups)):
            for indices in (train, val, test):
                self.assertTrue(np.any(groups[indices] == group))
        self.assertEqual(len(train) + len(val) + len(test), len(groups))


if __name__ == "__main__":
    unittest.main()
