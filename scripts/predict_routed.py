#!/usr/bin/env python3
"""Run the input-size router across the general and 32x32-specialist models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.model_runner import FrozenDetector  # noqa: E402
from aidetect.routing import route_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--base-bundle",
        type=Path,
        default=REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz",
    )
    parser.add_argument(
        "--specialist-bundle",
        type=Path,
        default=REPO / "artifacts/models/cifake32_clipdino_specialist_v1.npz",
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Image.open(args.image) as image:
        width, height = image.size
    route = route_model(width, height)
    bundle = args.specialist_bundle if route == "cifake32-specialist" else args.base_bundle
    detector = FrozenDetector(bundle, device=args.device, allow_download=False)
    result = detector.predict(args.image)
    result.update(
        {
            "input_width": width,
            "input_height": height,
            "route": route,
        }
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
