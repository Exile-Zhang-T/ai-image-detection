"""Build explicit reliability-feature proxies from cached spectral statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]

FEATURE_NAMES = np.asarray(
    [
        "res_std",
        "res_absmean",
        "res_kurtosis",
        "res_skew",
        "spectral_slope",
        "spectral_intercept",
        "spectral_r2",
        "band_low",
        "band_mid",
        "band_high",
        "high_low",
        "mid_low",
        "ac_10",
        "ac_01",
        "ac_11",
        "ac_20",
        "ac_02",
        "ac_22",
        "block_std",
        "block_cv",
        "peak_ratio",
        "peak_p999",
        "chroma_rg",
        "chroma_gb",
        "chroma_rb",
        "grad_res_corr",
        "jpeg_grid_x",
        "jpeg_grid_y",
    ]
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _proxies(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError("spectral features do not match the expected 28 columns")
    high_frequency_energy = features[:, 9]
    blur_score = 1.0 / (1.0 + np.maximum(features[:, 0], 0.0))
    jpeg_blockiness = np.hypot(features[:, 26], features[:, 27])
    return np.column_stack(
        [high_frequency_energy, blur_score, jpeg_blockiness]
    ).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wildfake-spectral",
        type=Path,
        default=Path(
            "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
            "wildfake_spectral.npz"
        ),
    )
    parser.add_argument(
        "--openfake-spectral",
        type=Path,
        default=Path(
            "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/results/"
            "openfake_spectral.npz"
        ),
    )
    parser.add_argument(
        "--wildfake-out",
        type=Path,
        default=REPO / "experiments/moe/wildfake_quality_proxy.npz",
    )
    parser.add_argument(
        "--openfake-out",
        type=Path,
        default=REPO / "experiments/moe/openfake_quality_proxy.npz",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO / "experiments/moe/quality_proxy_report.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.wildfake_spectral, allow_pickle=False) as archive:
        wildfake_features = _proxies(archive["features"])
        wildfake_y = np.asarray(archive["y"], dtype=np.int64)
        wildfake_groups = np.asarray(archive["group"]).astype(str)
        wildfake_conditions = np.asarray(archive["condition"]).astype(str)
    np.savez_compressed(
        args.wildfake_out,
        features=wildfake_features,
        feature_names=np.asarray(
            [
                "high_frequency_energy_proxy",
                "blur_score_proxy",
                "jpeg_blockiness_score_proxy",
            ]
        ),
        row_index=np.arange(len(wildfake_y), dtype=np.int64),
        group=wildfake_groups,
        condition=wildfake_conditions,
        raw_label=np.asarray(["real" if value == 1 else "fake" for value in wildfake_y]),
    )

    with np.load(args.openfake_spectral, allow_pickle=False) as archive:
        train_features = _proxies(archive["train_png"])
        test_features = _proxies(archive["test_png"])
        train_y = np.asarray(archive["train_y"], dtype=np.int64)
        test_y = np.asarray(archive["test_y"], dtype=np.int64)
        train_models = np.asarray(archive["train_model"]).astype(str)
        test_models = np.asarray(archive["test_model"]).astype(str)
    np.savez_compressed(
        args.openfake_out,
        train_features=train_features,
        test_features=test_features,
        feature_names=np.asarray(
            [
                "high_frequency_energy_proxy",
                "blur_score_proxy",
                "jpeg_blockiness_score_proxy",
            ]
        ),
        train_y_ai=train_y,
        test_y_ai=test_y,
        train_model=train_models,
        test_model=test_models,
    )

    report = {
        "schema_version": 1,
        "status": "proxy",
        "exact_pixel_quality_features": False,
        "high_frequency_energy_proxy": "spectral band_high",
        "blur_score_proxy": "1 / (1 + positive residual standard deviation)",
        "jpeg_blockiness_score_proxy": "hypot(jpeg_grid_x, jpeg_grid_y)",
        "sources": {
            "wildfake": {
                "path": str(args.wildfake_spectral),
                "sha256": _sha256(args.wildfake_spectral),
            },
            "openfake": {
                "path": str(args.openfake_spectral),
                "sha256": _sha256(args.openfake_spectral),
            },
        },
        "outputs": {
            "wildfake": str(args.wildfake_out),
            "openfake": str(args.openfake_out),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
