"""Extract noise-residual and radial-spectrum descriptors from OpenFakeTiny.

Two containers are extracted from the same resized pixels:
  * png  - 128x128 RGB, lossless
  * jpeg - 128x128 RGB, JPEG quality 90 (the CLIP/DINO input pipeline)

The pair is intentional. A descriptor that only works in one container is a
container cue, not a stable generation-process cue.
"""

from __future__ import annotations

import argparse
import io
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import kurtosis, skew

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = 128


def radial_masks(size=SIZE):
    yy, xx = np.mgrid[-size // 2:size // 2, -size // 2:size // 2]
    radius = np.sqrt(xx**2 + yy**2).astype(int)
    return {k: radius == k for k in range(1, size // 2 + 1)}


RADIAL = radial_masks()


def decode_canon(value, jpeg):
    image = Image.open(io.BytesIO(value)).convert("RGB").resize(
        (SIZE, SIZE), Image.Resampling.LANCZOS
    )
    if jpeg:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def autocorr(a, dy, dx):
    h, w = a.shape
    aa = a - a.mean()
    num = float(np.mean(aa[dy:, dx:] * aa[: h - dy, : w - dx]))
    return num / (float(aa.var()) + 1e-8)


def spectral_features(rgb):
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    res = gray - gaussian_filter(gray, 1.0)
    out = [
        float(res.std()),
        float(np.mean(np.abs(res))),
        float(kurtosis(res.ravel(), fisher=True)),
        float(skew(res.ravel())),
    ]

    # Radial power spectrum, log-log slope and band fractions.
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    radii, vals = [], []
    band = {}
    for k, mask in RADIAL.items():
        if not mask.any():
            continue
        v = float(power[mask].mean())
        radii.append(k)
        vals.append(v)
        band[k] = v
    radii = np.asarray(radii, float)
    vals = np.asarray(vals, float) + 1e-12
    ok = (radii >= 2) & (radii <= 48)
    slope, intercept = np.polyfit(np.log(radii[ok]), np.log(vals[ok]), 1)
    pred = slope * np.log(radii[ok]) + intercept
    ss_res = float(np.sum((np.log(vals[ok]) - pred) ** 2))
    ss_tot = float(np.sum((np.log(vals[ok]) - np.log(vals[ok]).mean()) ** 2))
    out += [float(slope), float(intercept), 1.0 - ss_res / (ss_tot + 1e-12)]

    def band_energy(lo, hi):
        return float(sum(v for k, v in band.items() if lo <= k <= hi))

    low = band_energy(1, 8)
    mid = band_energy(9, 24)
    high = band_energy(25, 64)
    total = low + mid + high + 1e-12
    out += [low / total, mid / total, high / total, high / (low + 1e-12),
            mid / (low + 1e-12)]

    # Residual spatial correlations: a generator upsampler often leaves
    # short-range correlations that a camera-noise model does not.
    out += [autocorr(res, 1, 0), autocorr(res, 0, 1),
            autocorr(res, 1, 1), autocorr(res, 2, 0),
            autocorr(res, 0, 2), autocorr(res, 2, 2)]

    # Local heterogeneity of the residual field.
    blocks = res.reshape(4, SIZE // 4, 4, SIZE // 4).transpose(0, 2, 1, 3)
    block_std = blocks.reshape(16, -1).std(1)
    out += [float(block_std.std()), float(block_std.std() / (block_std.mean() + 1e-8))]

    # Spectral peakiness (periodic artifacts).
    center = power.copy()
    cy, cx = SIZE // 2, SIZE // 2
    center[cy - 1:cy + 2, cx - 1:cx + 2] = 0
    out += [float(center.max() / (np.median(center) + 1e-12)),
            float(np.percentile(center, 99.9) / (np.median(center) + 1e-12))]

    # Chromatic residual correlations and gradient coupling.
    res_ch = [rgb[..., c] - gaussian_filter(rgb[..., c], 1.0) for c in range(3)]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        out.append(float(np.corrcoef(res_ch[a].ravel(), res_ch[b].ravel())[0, 1]))
    gx = np.diff(gray, axis=1)[:-1]
    gy = np.diff(gray, axis=0)[:, :-1]
    grad = np.sqrt(gx**2 + gy**2)
    out.append(float(np.corrcoef(grad.ravel(), np.abs(res[1:, 1:]).ravel())[0, 1]))

    # JPEG 8x8 grid energy relative to non-grid transitions.
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    gx_grid = np.mean(dx[:, 7::8])
    gx_other = np.mean(np.delete(dx, np.s_[7::8], axis=1))
    gy_grid = np.mean(dy[7::8, :])
    gy_other = np.mean(np.delete(dy, np.s_[7::8], axis=0))
    out += [float(gx_grid / (gx_other + 1e-12)),
            float(gy_grid / (gy_other + 1e-12))]
    return np.asarray(out, dtype=np.float32)


FEATURE_NAMES = [
    "res_std", "res_absmean", "res_kurtosis", "res_skew",
    "spectral_slope", "spectral_intercept", "spectral_r2",
    "band_low", "band_mid", "band_high", "high_low", "mid_low",
    "ac_10", "ac_01", "ac_11", "ac_20", "ac_02", "ac_22",
    "block_std", "block_cv", "peak_ratio", "peak_p999",
    "chroma_rg", "chroma_gb", "chroma_rb", "grad_res_corr",
    "jpeg_grid_x", "jpeg_grid_y",
]


def process_parquet(path, jpeg):
    table = pq.ParquetFile(path)
    feats, labels, models = [], [], []
    for batch in table.iter_batches(
        batch_size=32, columns=["image", "label", "model"]
    ):
        for i in range(batch.num_rows):
            row = {k: batch.column(k)[i].as_py() for k in batch.schema.names}
            im = row["image"]
            raw = im["bytes"] if isinstance(im, dict) else im
            rgb = decode_canon(raw, jpeg)
            feats.append(spectral_features(rgb))
            labels.append(0 if str(row["label"]).lower() == "real" else 1)
            models.append(str(row["model"]))
    return np.stack(feats), np.asarray(labels, dtype=np.int64), np.asarray(models)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_spectral.npz"))
    args = ap.parse_args()
    out = {}
    for name, paths in (("train", args.train), ("test", [args.test])):
        for container in ("png", "jpeg"):
            blocks = [process_parquet(p, container == "jpeg") for p in paths]
            out[f"{name}_{container}"] = np.concatenate([b[0] for b in blocks])
            out[f"{name}_y"] = np.concatenate([b[1] for b in blocks])
            out[f"{name}_model"] = np.concatenate([b[2] for b in blocks])
            print("done", name, container, out[f"{name}_{container}"].shape, flush=True)
    out["feature_names"] = np.asarray(FEATURE_NAMES)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
