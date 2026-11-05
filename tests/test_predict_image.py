import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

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
            return {'model_score': 0.6, 'threshold': 0.5, 'prediction': 'ai', 'model_version': cli.EXPECTED_VERSION}
        result = cli.predict(self.image, self.model, backend=backend)
        self.assertEqual(result, {'model_score': 0.6, 'threshold': 0.5, 'prediction': 'ai',
                                  'model_version': cli.EXPECTED_VERSION, 'calibrated_probability': None})
        json.dumps(result, allow_nan=False)

    def test_jpeg_and_explicit_download(self):
        image = self.root / 'sample.jpg'
        Image.new('RGB', (4, 4)).save(image)
        def backend(image, model, *, allow_download):
            self.assertTrue(allow_download)
            return {'model_score': 0.2, 'threshold': 0.5, 'prediction': 'real', 'model_version': cli.EXPECTED_VERSION}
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

    def test_missing_backend_fails_without_fake_prediction(self):
        stderr, stdout = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
            code = cli.main([str(self.image), '--model', str(self.model)])
        self.assertEqual(code, 1)
        self.assertIn('Model inference failed', stderr.getvalue())
        self.assertEqual(stdout.getvalue(), '')

    def test_detector_is_called_with_cpu_and_download_opt_in(self):
        import sys
        import types
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy is required for backend integration')
        detector = mock.Mock()
        detector.bundle = {'model_version': np.asarray(cli.EXPECTED_VERSION)}
        detector.predict.return_value = {'model_score': .9, 'threshold': .8,
            'prediction': 'ai', 'model_version': cli.EXPECTED_VERSION}
        factory = mock.Mock(return_value=detector)
        module = types.ModuleType('aidetect.model_runner')
        module.FrozenDetector = factory
        package = types.ModuleType('aidetect')
        package.__path__ = []
        with mock.patch.dict(sys.modules, {'aidetect': package, 'aidetect.model_runner': module}):
            result = cli.predict(self.image, self.model, allow_download=True)
        factory.assert_called_once_with(self.model, device='cpu', allow_download=True)
        detector.predict.assert_called_once_with(self.image)
        self.assertEqual(result['prediction'], 'ai')

    def test_corrupt_bundle_reports_error_without_traceback(self):
        import sys
        import types
        module = types.ModuleType('aidetect.model_runner')
        module.FrozenDetector = mock.Mock(side_effect=zipfile.BadZipFile('invalid zip'))
        package = types.ModuleType('aidetect')
        package.__path__ = []
        with mock.patch.dict(sys.modules, {'aidetect': package, 'aidetect.model_runner': module}):
            with self.assertRaisesRegex(cli.InferenceError, 'invalid zip'):
                cli.predict(self.image, self.model)


@unittest.skipUnless(os.environ.get('RUN_MODEL_INTEGRATION') == '1', 'requires model weights in local cache')
class FrozenModelIntegrationTests(unittest.TestCase):
    def test_reference_images_on_cpu_offline(self):
        root = SCRIPT.parents[1]
        for filename, expected, label in [('real_imagenet_sample.png', .6502269765, 'real'),
                                           ('ai_biggan_sample.jpg', .9897354600, 'ai')]:
            with self.subTest(filename=filename):
                result = cli.predict(root / 'tests/fixtures' / filename, cli.DEFAULT_MODEL)
                self.assertAlmostEqual(result['model_score'], expected, delta=5e-4)
                self.assertEqual(result['prediction'], label)
                self.assertIsNone(result['calibrated_probability'])


if __name__ == '__main__':
    unittest.main()
