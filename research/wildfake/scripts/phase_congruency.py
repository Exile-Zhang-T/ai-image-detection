"""Scale-consistent phase features using a small Gabor bank."""

from __future__ import annotations

import argparse
import io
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
    "real": ("ImageNet_val", "validation-{shard:05d}-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-{shard:05d}-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-{shard:05d}-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-{shard:05d}-of-00021.parquet", 1),
}
SCALES = (1.2, 2.4, 4.8, 9.6)
ORIENTATIONS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
FEATURE_NAMES = (
    [f"pc_mean_o{i}" for i in range(4)]
    + [f"pc_p90_o{i}" for i in range(4)]
    + [f"pc_area_o{i}" for i in range(4)]
    + ["pc_mean", "pc_p90", "pc_area", "phase_amp_corr", "phase_dispersion"]
)


def _responses(gray: np.ndarray) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    amps, phases = [], []
    for sigma in SCALES:
        ksize = int(6 * sigma) | 1
        amp_row, phase_row = [], []
        for theta in ORIENTATIONS:
            real = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, 3.0 * sigma, 0.5, 0.0,
                ktype=cv2.CV_32F,
            )
            imag = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, 3.0 * sigma, 0.5,
                np.pi / 2, ktype=cv2.CV_32F,
            )
            r = cv2.filter2D(gray, cv2.CV_32F, real)
            i = cv2.filter2D(gray, cv2.CV_32F, imag)
            amp_row.append(np.sqrt(r * r + i * i))
            phase_row.append(np.arctan2(i, r))
        amps.append(amp_row)
        phases.append(phase_row)
    return amps, phases


def phase_stats(image: Image.Image, size: int = 256) -> np.ndarray:
    im = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    amps, phases = _responses(gray)
    features = []
    all_pc = []
    all_amp = []
    for o in range(4):
        vec = np.zeros_like(gray, dtype=np.complex64)
        denom = np.zeros_like(gray, dtype=np.float32)
        for s in range(len(SCALES)):
            a, p = amps[s][o], phases[s][o]
            vec += a * np.exp(1j * p)
            denom += a
        pc = np.abs(vec) / np.maximum(denom, 1e-8)
        all_pc.append(pc)
        all_amp.append(denom)
        features.extend([
            float(pc.mean()),
            float(np.quantile(pc, 0.90)),
            float(np.mean(pc > 0.45)),
        ])
    pc_all = np.mean(np.stack(all_pc, 0), axis=0)
    amp_all = np.mean(np.stack(all_amp, 0), axis=0)
    amp_corr = float(np.corrcoef(pc_all.ravel(), amp_all.ravel())[0, 1]) if np.std(pc_all) > 1e-8 and np.std(amp_all) > 1e-8 else 0.0
    # Phase differences between adjacent scales; low dispersion means a more
    # coherent multiscale edge.
    diffs = []
    for o in range(4):
        for s in range(len(SCALES) - 1):
            diffs.append(np.angle(np.exp(1j * (phases[s + 1][o] - phases[s][o]))))
    if diffs:
        phase_dispersion = float(np.mean([np.std(x) for x in diffs]))
    else:
        phase_dispersion = 0.0
    features.extend([
        float(pc_all.mean()),
        float(np.quantile(pc_all, 0.90)),
        float(np.mean(pc_all > 0.45)),
        amp_corr,
        phase_dispersion,
    ])
    return np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0)


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _path(source: str, shard: int) -> str | None:
    folder, template, _ = FILES[source]
    p = os.path.join(DATA_ROOTS[shard], folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(shards: Iterable[int], limit: int, sources: list[str], out: str) -> None:
    arrays = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            rows = []
            for i, sample in enumerate(
                iter_parquet(path, source=source, label=FILES[source][2], limit=limit)
            ):
                rows.append(phase_stats(canonicalize(sample.image)))
                if (i + 1) % 100 == 0:
                    print(f"  {source} shard {shard}: {i + 1}/{limit}", flush=True)
            arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
            print(f"[done] {source} shard {shard}: {len(rows)}", flush=True)
    payload = {source + "_phase": np.concatenate(blocks, axis=0) for source, blocks in arrays.items()}
    payload["feature_names"] = np.asarray(FEATURE_NAMES)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0,1,2")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "phase_congruency.npz"))
    args = ap.parse_args()
    extract_cache(
        [int(x) for x in args.shards.split(",") if x.strip()],
        args.limit,
        [x.strip() for x in args.sources.split(",") if x.strip()],
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
