"""Extract projective-geometry features from line fields.

This is a deliberately different representation from the earlier CLIP/DINO
experiments.  The features ask whether long image lines are explained by a
small set of vanishing points, not whether the image looks like a generator's
training distribution.

Usage:
    python scripts/projective_geometry.py --shards 0,1,2 --limit 800
    python scripts/projective_geometry.py --shards 0 --limit 120 --sources all
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))

from aidetect.data import iter_parquet  # noqa: E402

DATA_ROOTS = {
    0: os.path.join(ROOT, "ai-image-detection", "data", "raw"),
    1: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
    2: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
}
FILES = {
    "real": ("ImageNet_val", "validation-{shard:05d}-of-00015.parquet", 0, 3000),
    "biggan": ("GenImage_BigGAN", "train-{shard:05d}-of-00008.parquet", 1, 4000),
    "adm": ("GenImage_ADM", "train-{shard:05d}-of-00046.parquet", 1, 3000),
    "glide": ("GenImage_glide", "train-{shard:05d}-of-00021.parquet", 1, 3000),
    "vqdm": ("GenImage_VQDM", "train-{shard:05d}-of-00032.parquet", 1, 3000),
    "midjourney": (
        "GenImage_MidJourney",
        "train-{shard:05d}-of-00402.parquet",
        1,
        3000,
    ),
    "wukong": ("GenImage_wukong", "train-{shard:05d}-of-00157.parquet", 1, 3000),
}

FEATURE_NAMES = [
    "n_lines",
    "total_length",
    "median_length",
    "orientation_entropy",
    "length_cv",
    "support",
    "coherence_1",
    "coherence_2",
    "coherence_3",
    "frac_inlier_1",
    "frac_inlier_2",
    "frac_inlier_3",
    "rank",
    "residual_median_1",
    "residual_p90_1",
    "residual_median_2",
    "residual_p90_2",
    "residual_median_3",
    "residual_p90_3",
    "vp_separation_12",
]


def _line_coeffs(segments: np.ndarray) -> np.ndarray:
    p1 = np.c_[segments[:, :2], np.ones(len(segments))]
    p2 = np.c_[segments[:, 2:], np.ones(len(segments))]
    return np.cross(p1, p2)


def _angular_residual(
    segments: np.ndarray,
    vp: np.ndarray,
) -> np.ndarray:
    """Angular residual of each segment with respect to a homogeneous VP."""
    if abs(vp[2]) < 1e-8:
        # A vanishing point at infinity is a direction, not a finite point.
        direction = vp[:2] / max(np.linalg.norm(vp[:2]), 1e-12)
        seg_dir = segments[:, 2:] - segments[:, :2]
        seg_unit = seg_dir / np.maximum(
            np.linalg.norm(seg_dir, axis=1, keepdims=True), 1e-12
        )
        cos_theta = np.abs(seg_unit @ direction)
        return np.degrees(np.arccos(np.clip(cos_theta, 0.0, 1.0)))
    v = vp[:2] / vp[2]
    mids = (segments[:, :2] + segments[:, 2:]) / 2.0
    directions = segments[:, 2:] - segments[:, :2]
    q = v[None, :] - mids
    denom = np.linalg.norm(directions, axis=1) * np.linalg.norm(q, axis=1)
    sin_theta = np.abs(
        directions[:, 0] * q[:, 1] - directions[:, 1] * q[:, 0]
    ) / np.maximum(denom, 1e-9)
    return np.degrees(np.arcsin(np.clip(sin_theta, 0.0, 1.0)))


def _candidate_vanishing_points(
    segments: np.ndarray,
    rng: np.random.RandomState,
    max_pairs: int = 2000,
) -> list[np.ndarray]:
    n = len(segments)
    if n < 2:
        return []
    lines = _line_coeffs(segments)
    directions = segments[:, 2:] - segments[:, :2]
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    pairs: list[tuple[int, int]]
    if n * (n - 1) // 2 <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        ii = rng.randint(0, n, max_pairs)
        jj = rng.randint(0, n, max_pairs)
        pairs = [(int(i), int(j)) for i, j in zip(ii, jj) if i != j]
    candidates: list[np.ndarray] = []
    for i, j in pairs:
        delta = abs((angles[i] - angles[j] + np.pi / 2) % np.pi - np.pi / 2)
        if delta < np.deg2rad(4.0):
            continue
        vp = np.cross(lines[i], lines[j])
        if abs(vp[2]) < 1e-8:
            # Parallel image lines meet at an ideal point.  Their direction is
            # still usable as a VP at infinity.
            vp = np.array([directions[i, 0], directions[i, 1], 0.0])
        else:
            vp = vp / vp[2]
            if np.max(np.abs(vp[:2])) > 8.0 * max(
                np.ptp(segments[:, :2]), 1.0
            ):
                continue
        candidates.append(vp)
    return candidates


def extract_one(
    image: Image.Image,
    seed: int = 0,
    max_side: int = 512,
    min_length: float = 24.0,
    tolerance_deg: float = 1.5,
    shuffle: bool = False,
) -> tuple[np.ndarray, int]:
    """Return one geometric feature vector and the number of usable segments."""
    im = image.convert("RGB")
    w, h = im.size
    scale = max_side / max(w, h)
    if scale != 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                       Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    found = detector.detect(gray)[0]
    if found is None:
        segments = np.empty((0, 4), dtype=np.float64)
    else:
        segments = found.reshape(-1, 4).astype(np.float64)
    lengths = np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1)
    keep = lengths >= min_length
    segments, lengths = segments[keep], lengths[keep]
    n = len(segments)
    if n == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32), 0

    # The shuffle control keeps the line-length distribution but destroys the
    # endpoint relationships that define incidence.
    if shuffle and n > 1:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        # Permute the endpoint blocks while preserving each segment's length.
        segments = segments[perm]
        # Rotate each segment's direction randomly; this breaks the original
        # line field without changing the endpoint set distribution.
        angles = rng.uniform(-np.pi, np.pi, n)
        mids = (segments[:, :2] + segments[:, 2:]) / 2.0
        half = lengths[:, None] / 2.0
        d = np.c_[np.cos(angles), np.sin(angles)] * half
        segments = np.c_[mids - d, mids + d]
        lengths = np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1)

    directions = segments[:, 2:] - segments[:, :2]
    angles = np.arctan2(directions[:, 1], directions[:, 0]) % np.pi
    orientation_hist = np.histogram(angles, bins=18, range=(0, np.pi))[0]
    orientation_p = orientation_hist / max(orientation_hist.sum(), 1)
    orientation_entropy = float(
        -np.sum(orientation_p[orientation_p > 0] * np.log(orientation_p[orientation_p > 0]))
        / np.log(len(orientation_p))
    )
    length_cv = float(lengths.std() / max(lengths.mean(), 1e-9))

    rng = np.random.RandomState(seed)
    candidates = _candidate_vanishing_points(segments, rng)
    active = np.ones(n, dtype=bool)
    selected: list[tuple[np.ndarray, float, int, float, float]] = []
    for _ in range(3):
        best: tuple[float, int, np.ndarray, np.ndarray] | None = None
        for vp in candidates:
            residual = _angular_residual(segments, vp)
            inlier = (residual <= tolerance_deg) & active
            if inlier.sum() < 3:
                continue
            weighted = float(lengths[inlier].sum())
            if best is None or weighted > best[0]:
                best = (weighted, int(inlier.sum()), vp, inlier)
        if best is None:
            break
        weighted, count, vp, inlier = best
        explained = weighted / max(float(lengths.sum()), 1e-9)
        if explained < 0.04:
            break
        residual = _angular_residual(segments[inlier], vp)
        selected.append(
            (
                vp,
                explained,
                count,
                float(np.median(residual)),
                float(np.quantile(residual, 0.90)),
            )
        )
        active &= ~inlier

    coh = [selected[i][1] if i < len(selected) else 0.0 for i in range(3)]
    frac = [selected[i][2] / n if i < len(selected) else 0.0 for i in range(3)]
    rmed = [selected[i][3] if i < len(selected) else tolerance_deg for i in range(3)]
    rp90 = [selected[i][4] if i < len(selected) else tolerance_deg for i in range(3)]
    if len(selected) >= 2:
        v1, v2 = selected[0][0], selected[1][0]
        if abs(v1[2]) > 1e-8 and abs(v2[2]) > 1e-8:
            a, b = v1[:2] / v1[2], v2[:2] / v2[2]
            sep = float(np.degrees(np.arccos(np.clip(
                np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9),
                -1.0, 1.0,
            ))))
        else:
            sep = 0.0
    else:
        sep = 0.0
    features = np.asarray(
        [
            n,
            lengths.sum() / max(float(max_side), 1.0),
            np.median(lengths) / max(float(max_side), 1.0),
            orientation_entropy,
            min(length_cv, 10.0),
            float(n >= 8),
            coh[0],
            coh[1],
            coh[2],
            frac[0],
            frac[1],
            frac[2],
            float(len(selected)),
            rmed[0],
            rp90[0],
            rmed[1],
            rp90[1],
            rmed[2],
            rp90[2],
            sep,
        ],
        dtype=np.float32,
    )
    return features, n


def _path(source: str, shard: int) -> str | None:
    folder, template, _, _ = FILES[source]
    root = DATA_ROOTS[shard]
    p = os.path.join(root, folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(
    shards: Iterable[int],
    limit: int,
    sources: list[str],
    out: str,
    shuffle: bool = False,
) -> None:
    arrays: dict[str, list[np.ndarray]] = {}
    counts: dict[str, list[int]] = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            _, _, label, _ = FILES[source]
            rows, n_segments = [], []
            for i, sample in enumerate(iter_parquet(path, source=source, label=label, limit=limit)):
                feat, n = extract_one(
                    sample.image,
                    seed=1000 * shard + i,
                    shuffle=shuffle,
                )
                rows.append(feat)
                n_segments.append(n)
                if (i + 1) % 100 == 0:
                    print(f"  {source} shard {shard}: {i + 1}/{limit}", flush=True)
            if rows:
                arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
                counts.setdefault(source, []).append(np.asarray(n_segments, dtype=np.int32))
                print(f"[done] {source} shard {shard}: {len(rows)} rows", flush=True)
    payload = {}
    for source, blocks in arrays.items():
        suffix = "_pg_shuffle" if shuffle else "_pg"
        payload[source + suffix] = np.concatenate(blocks, axis=0)
        payload[source + "_segments"] = np.concatenate(counts[source], axis=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0,1,2")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "projective_geometry.npz"))
    ap.add_argument("--shuffle", action="store_true", help="extract the line-shuffle control")
    args = ap.parse_args()
    shards = [int(x) for x in args.shards.split(",") if x.strip()]
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    extract_cache(shards, args.limit, sources, args.out, shuffle=args.shuffle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
