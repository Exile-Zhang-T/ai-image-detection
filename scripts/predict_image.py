"""Single-image inference contract; the frozen model backend is pending."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


class InferenceError(Exception):
    """A user-facing input or model error."""


def predict(image_path, model_path, allow_download=False, *, backend=None):
    """Run a supplied backend and validate its result; never invent a prediction."""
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
    if not model_path.exists():
        raise InferenceError(f'Model asset not found: {model_path}')
    if backend is None:
        raise InferenceError('Frozen model backend is not yet available; see MODEL_FREEZE.md when provided')
    result = backend(image_path, model_path, allow_download=allow_download)
    score, threshold = float(result['model_score']), float(result['threshold'])
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise InferenceError('Backend returned a non-finite score or threshold')
    return {'model_score': score, 'threshold': threshold,
            'prediction': result['prediction'], 'calibrated_probability': None,
            'model_version': result['model_version']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', help='Path to a JPEG or PNG image')
    parser.add_argument('--model', required=True, help='Path to the frozen model asset')
    parser.add_argument('--allow-download', action='store_true',
                        help='Allow pretrained weights to be downloaded (disabled by default)')
    args = parser.parse_args(argv)
    try:
        result = predict(args.image, args.model, args.allow_download)
    except InferenceError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
