import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'predict_image.py'
spec = importlib.util.spec_from_file_location('predict_image', SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class InferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / 'model.json'
        self.model.write_text('{}')
        self.image = self.root / 'sample.png'
        Image.new('RGB', (4, 4), 'red').save(self.image)

    def test_contract_and_offline_default(self):
        def backend(image, model, *, allow_download):
            self.assertFalse(allow_download)
            return {'model_score': 0.6, 'threshold': 0.5, 'prediction': 'ai', 'model_version': 'test'}
        result = cli.predict(self.image, self.model, backend=backend)
        self.assertEqual(result, {'model_score': 0.6, 'threshold': 0.5, 'prediction': 'ai',
                                  'model_version': 'test', 'calibrated_probability': None})
        json.dumps(result, allow_nan=False)

    def test_jpeg_and_explicit_download(self):
        image = self.root / 'sample.jpg'
        Image.new('RGB', (4, 4)).save(image)
        def backend(image, model, *, allow_download):
            self.assertTrue(allow_download)
            return {'model_score': 0.2, 'threshold': 0.5, 'prediction': 'real', 'model_version': 'test'}
        self.assertEqual(cli.predict(image, self.model, True, backend=backend)['prediction'], 'real')

    def test_missing_and_invalid_input(self):
        with self.assertRaisesRegex(cli.InferenceError, 'Image file not found'):
            cli.predict(self.root / 'missing.png', self.model)
        invalid = self.root / 'invalid.png'
        invalid.write_text('not an image')
        with self.assertRaisesRegex(cli.InferenceError, 'Cannot read image'):
            cli.predict(invalid, self.model)
        with self.assertRaisesRegex(cli.InferenceError, 'Model asset not found'):
            cli.predict(self.image, self.root / 'missing-model')

    def test_unimplemented_backend_fails_without_fake_prediction(self):
        stderr, stdout = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
            code = cli.main([str(self.image), '--model', str(self.model)])
        self.assertEqual(code, 1)
        self.assertIn('backend is not yet available', stderr.getvalue())
        self.assertEqual(stdout.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
