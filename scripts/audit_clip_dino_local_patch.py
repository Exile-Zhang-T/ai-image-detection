"""Run a five-seed CLIP versus DINOv2 local-patch feature audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.local_audit import evaluate_feature_spaces  # noqa: E402


UNCHARTED = Path("/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_aligned(
    clip_path: Path,
    dino_path: Path,
) -> tuple[np.ndarray, ...]:
    with np.load(clip_path, allow_pickle=False) as clip_zip:
        clip = np.asarray(clip_zip["l10"], dtype=np.float64)
        raw_labels = np.asarray(clip_zip["y"], dtype=np.int64)
        groups = np.asarray(clip_zip["group"]).astype(str)
        conditions = np.asarray(clip_zip["condition"]).astype(str)
    with np.load(dino_path, allow_pickle=False) as dino_zip:
        dino_mean = np.asarray(dino_zip["mean_tokens"], dtype=np.float64)
        patch_statistics = np.asarray(
            dino_zip["features"],
            dtype=np.float64,
        )
        index = np.asarray(dino_zip["index"], dtype=np.int64)
        dino_labels = np.asarray(dino_zip["y"], dtype=np.int64)
        dino_groups = np.asarray(dino_zip["group"]).astype(str)
        dino_conditions = np.asarray(dino_zip["condition"]).astype(str)
    if index.shape != (len(clip),):
        raise ValueError("DINO index must have one entry per CLIP row")
    if len(np.unique(index)) != len(clip):
        raise ValueError("DINO index must cover every CLIP row exactly once")
    order = np.argsort(index)
    dino_mean = dino_mean[order]
    patch_statistics = patch_statistics[order]
    if not np.array_equal(raw_labels[index], dino_labels):
        raise ValueError("CLIP and DINO labels do not align")
    if not np.array_equal(groups[index], dino_groups):
        raise ValueError("CLIP and DINO generators do not align")
    if not np.array_equal(conditions[index], dino_conditions):
        raise ValueError("CLIP and DINO conditions do not align")
    labels = 1 - raw_labels
    return (
        clip,
        dino_mean,
        patch_statistics,
        labels,
        groups,
        conditions,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clip-cache",
        type=Path,
        default=UNCHARTED / "wildfake_features.npz",
    )
    parser.add_argument(
        "--dino-cache",
        type=Path,
        default=UNCHARTED / "wildfake_patch_features_corrected.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/local_audit/wildfake_patch_5seed.json",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    arrays = _load_aligned(args.clip_cache, args.dino_cache)
    result = evaluate_feature_spaces(
        *arrays,
        seeds=tuple(range(args.seeds)),
        c_grid=(0.001, 0.01, 0.1, 1.0),
        bootstrap_draws=args.bootstrap,
    )
    result["sources"] = {
        "clip": {
            "path": str(args.clip_cache),
            "sha256": _sha256(args.clip_cache),
        },
        "dino": {
            "path": str(args.dino_cache),
            "sha256": _sha256(args.dino_cache),
            "dino_features": "mean_tokens",
            "patch_features": "features[29]",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "methods": {
                    name: {
                        "all_real_macro": values["all_real_macro"],
                        "matched_real_macro": values["matched_real_macro"],
                    }
                    for name, values in result["methods"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
