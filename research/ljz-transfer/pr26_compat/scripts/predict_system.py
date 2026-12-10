#!/usr/bin/env python3
"""Run the routed detector on one JPEG/PNG image and print a JSON decision."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.adaptation import TargetSelector, load_profile  # noqa: E402
from aidetect.system import SystemDetector  # noqa: E402


DEFAULTS = {
    "legacy": REPO / "artifacts/models/clipdino_mean_latefusion_v1.npz",
    "modern": REPO / "artifacts/models/openfake_modern_clip_v1.npz",
    "specialist": REPO / "artifacts/models/cifake32_clipdino_specialist_v1.npz",
    "router": REPO / "artifacts/models/domain_router_legacy_vs_modern_v1.npz",
    "calibration": REPO / "artifacts/models/legacy_calibration_v1.npz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--legacy-bundle", type=Path, default=DEFAULTS["legacy"])
    parser.add_argument("--modern-bundle", type=Path, default=DEFAULTS["modern"])
    parser.add_argument("--specialist-bundle", type=Path, default=DEFAULTS["specialist"])
    parser.add_argument("--router-bundle", type=Path, default=DEFAULTS["router"])
    parser.add_argument(
        "--legacy-calibration", type=Path, default=DEFAULTS["calibration"]
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--abstain-margin", type=float, default=0.0)
    parser.add_argument(
        "--target-profile",
        type=Path,
        default=None,
        help="Optional TargetProfile JSON; bypasses the router for a declared domain.",
    )
    parser.add_argument(
        "--target-selector",
        type=Path,
        default=None,
        help="Optional TargetSelector artifact for registered-domain auto-selection.",
    )
    parser.add_argument(
        "--registered-target-profile",
        type=Path,
        default=None,
        help="TargetProfile paired with --target-selector.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        selector = (
            TargetSelector.load(args.target_selector)
            if args.target_selector is not None
            else None
        )
        registered_profile = (
            load_profile(args.registered_target_profile)
            if args.registered_target_profile is not None
            else None
        )
        detector = SystemDetector(
            args.legacy_bundle,
            args.modern_bundle,
            args.specialist_bundle,
            args.router_bundle,
            args.legacy_calibration,
            device=args.device,
            allow_download=args.allow_download,
            abstain_margin=args.abstain_margin,
            target_selector=selector,
            registered_target_profile=registered_profile,
        )
        profile = (
            load_profile(args.target_profile)
            if args.target_profile is not None
            else None
        )
        result = detector.predict(args.image, target_profile=profile)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

