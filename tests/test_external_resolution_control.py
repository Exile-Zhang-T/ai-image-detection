import importlib.util
import sys
import unittest
from pathlib import Path

from PIL import Image


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "external_resolution_control",
    REPO / "scripts" / "external_resolution_control.py",
)
assert SPEC is not None and SPEC.loader is not None
resolution_control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resolution_control)


class ExternalResolutionControlTests(unittest.TestCase):
    def test_jpeg32_control_has_declared_size_and_rgb_mode(self):
        image = Image.new("RGBA", (96, 64), color=(10, 20, 30, 40))
        result = resolution_control.resized_jpeg32(image)
        self.assertEqual(result.size, (32, 32))
        self.assertEqual(result.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
