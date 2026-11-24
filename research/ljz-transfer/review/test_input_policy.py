import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / 'src'))
from input_policy import normalize_image
from aidetect.system import SystemDetector


class InputPolicyTests(unittest.TestCase):
    def test_large_input_is_rejected_then_normalized_and_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'large.png'
            output = Path(directory) / 'normalized.png'
            Image.new('RGB', (6000, 3000), 'navy').save(source)
            detector = object.__new__(SystemDetector)
            with self.assertRaisesRegex(ValueError, '16 MP'):
                detector._validate_image(source)
            normalize_image(source, output)
            self.assertEqual(detector._validate_image(output), (2048, 1024, 'PNG'))

    def test_small_input_retains_dimensions_and_rgb_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'small.png'
            output = Path(directory) / 'normalized.png'
            Image.new('RGB', (31, 19), (13, 25, 99)).save(source)
            normalize_image(source, output)
            with Image.open(output) as image:
                self.assertEqual(image.size, (31, 19))
                self.assertEqual(image.getpixel((0, 0)), (13, 25, 99))


if __name__ == '__main__':
    unittest.main()
