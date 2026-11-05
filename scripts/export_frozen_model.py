"""Export the frozen CLIP + DINO mean-token late-fusion inference bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aidetect.freeze import build_bundle_from_caches  # noqa: E402


DEFAULT_CLIP = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
DEFAULT_DINO = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_patch_features_corrected.npz"
)
DEFAULT_MODEL = ROOT / "artifacts" / "models" / "clipdino_mean_latefusion_v1.npz"
DEFAULT_REPORT = ROOT / "artifacts" / "models" / "clipdino_mean_latefusion_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--clip-cache", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--dino-cache", type=Path, default=DEFAULT_DINO)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--model-version",
        default="wildfake-clipdino-mean-latefusion-v1",
    )
    parser.add_argument(
        "--feature-cache-dataset-id",
        default="exile86/uncharted-wildfake-30k-feature-handoff",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_bundle_from_caches(
        args.clip_cache,
        args.dino_cache,
        args.model_out,
        args.report_out,
        model_version=args.model_version,
        feature_cache_dataset_id=args.feature_cache_dataset_id,
        random_state=args.seed,
        threshold_quantile=args.threshold_quantile,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
