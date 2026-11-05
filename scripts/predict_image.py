"""Run the frozen detector on one JPEG or PNG image."""
from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
EXPECTED_VERSION = 'wildfake-clipdino-mean-latefusion-v1'
DEFAULT_MODEL = ROOT / 'artifacts/models/clipdino_mean_latefusion_v1.npz'

class InferenceError(Exception):
    """A user-facing input or model error."""


def predict(image_path, model_path, allow_download=False, *, backend=None, device='cpu'):
    """Run the frozen detector; tests may supply a compatible backend."""
    image_path, model_path = Path(image_path), Path(model_path)
    if not image_path.is_file():
        raise InferenceError(f"Image file not found: {image_path}")
    if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
        raise InferenceError('Image must be JPEG or PNG')
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise InferenceError('Pillow is required; install project requirements') from exc
    try:
        with Image.open(image_path) as image:
            if image.format not in {'JPEG', 'PNG'}:
                raise InferenceError('Image contents must be JPEG or PNG')
            image.verify()
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise InferenceError(f'Cannot read image: {image_path}') from exc
    if not model_path.is_file():
        raise InferenceError(f'Model asset not found: {model_path}')
    if backend is None:
        try:
            from aidetect.model_runner import FrozenDetector
            detector = FrozenDetector(model_path, device=device, allow_download=allow_download)
            import numpy as np
            version = str(np.asarray(detector.bundle['model_version']).reshape(()))
            if version != EXPECTED_VERSION:
                raise InferenceError(f'Unsupported model version: {version}')
            result = detector.predict(image_path)
        except InferenceError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            raise InferenceError(f'Model inference failed: {exc}') from exc
    else:
        result = backend(image_path, model_path, allow_download=allow_download)
    try:
        score, threshold = float(result['model_score']), float(result['threshold'])
        prediction, version = result['prediction'], result['model_version']
    except (KeyError, TypeError, ValueError) as exc:
        raise InferenceError(f'Invalid model output: {exc}') from exc
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise InferenceError('Backend returned a non-finite score or threshold')
    if prediction not in {'real', 'ai'} or version != EXPECTED_VERSION:
        raise InferenceError('Backend returned an invalid prediction or model version')
    return {'model_score': score, 'threshold': threshold,
            'prediction': prediction, 'calibrated_probability': None,
            'model_version': version}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', help='Path to a JPEG or PNG image')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Path to the frozen model bundle')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu', help='Inference device (default: cpu)')
    parser.add_argument('--allow-download', action='store_true',
                        help='Allow pretrained weights to be downloaded (disabled by default)')
    args = parser.parse_args(argv)
    try:
        result = predict(args.image, args.model, args.allow_download, device=args.device)
    except InferenceError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
