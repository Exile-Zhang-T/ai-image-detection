"""Kaggle-side WildFake spectral/noise-residual extraction (JPEG90)."""

from __future__ import annotations

import io
import os

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import kurtosis, skew

REPO = "buxtcodes/WildFake-Sample"
FILES = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]
SIZE = 128


def radial_masks(size=SIZE):
    yy, xx = np.mgrid[-size // 2:size // 2, -size // 2:size // 2]
    radius = np.sqrt(xx**2 + yy**2).astype(int)
    return {k: radius == k for k in range(1, size // 2 + 1)}


RADIAL = radial_masks()


def decode_canon(value):
    image = Image.open(io.BytesIO(value)).convert("RGB").resize(
        (SIZE, SIZE), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0


def autocorr(a, dy, dx):
    h, w = a.shape
    aa = a - a.mean()
    num = float(np.mean(aa[dy:, dx:] * aa[: h - dy, : w - dx]))
    return num / (float(aa.var()) + 1e-8)


def spectral_features(rgb):
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    res = gray - gaussian_filter(gray, 1.0)
    out = [
        float(res.std()), float(np.mean(np.abs(res))),
        float(kurtosis(res.ravel(), fisher=True)), float(skew(res.ravel())),
    ]
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    radii, vals, band = [], [], {}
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

    def be(lo, hi):
        return float(sum(v for k, v in band.items() if lo <= k <= hi))

    low, mid, high = be(1, 8), be(9, 24), be(25, 64)
    total = low + mid + high + 1e-12
    out += [low / total, mid / total, high / total, high / (low + 1e-12),
            mid / (low + 1e-12)]
    out += [autocorr(res, 1, 0), autocorr(res, 0, 1),
            autocorr(res, 1, 1), autocorr(res, 2, 0),
            autocorr(res, 0, 2), autocorr(res, 2, 2)]
    blocks = res.reshape(4, SIZE // 4, 4, SIZE // 4).transpose(0, 2, 1, 3)
    bs = blocks.reshape(16, -1).std(1)
    out += [float(bs.std()), float(bs.std() / (bs.mean() + 1e-8))]
    center = power.copy()
    cy, cx = SIZE // 2, SIZE // 2
    center[cy - 1:cy + 2, cx - 1:cx + 2] = 0
    out += [float(center.max() / (np.median(center) + 1e-12)),
            float(np.percentile(center, 99.9) / (np.median(center) + 1e-12))]
    res_ch = [rgb[..., c] - gaussian_filter(rgb[..., c], 1.0) for c in range(3)]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        out.append(float(np.corrcoef(res_ch[a].ravel(), res_ch[b].ravel())[0, 1]))
    gx = np.diff(gray, axis=1)[:-1]
    gy = np.diff(gray, axis=0)[:, :-1]
    grad = np.sqrt(gx**2 + gy**2)
    out.append(float(np.corrcoef(grad.ravel(), np.abs(res[1:, 1:]).ravel())[0, 1]))
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    gx_grid = np.mean(dx[:, 7::8])
    gx_other = np.mean(np.delete(dx, np.s_[7::8], axis=1))
    gy_grid = np.mean(dy[7::8, :])
    gy_other = np.mean(np.delete(dy, np.s_[7::8], axis=0))
    out += [float(gx_grid / (gx_other + 1e-12)),
            float(gy_grid / (gy_other + 1e-12))]
    return np.asarray(out, dtype=np.float32)


def main():
    feats, labels, groups, conditions, indices = [], [], [], [], []
    seen = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["image_bytes", "split", "group", "condition"],
        ):
            for i in range(batch.num_rows):
                feats.append(spectral_features(
                    decode_canon(batch.column("image_bytes")[i].as_py())
                ))
                indices.append(len(feats) - 1)
                labels.append(0 if str(batch.column("split")[i].as_py()).lower()
                              == "fake" else 1)
                groups.append(batch.column("group")[i].as_py())
                conditions.append(batch.column("condition")[i].as_py())
            seen = len(feats)
            print("processed", len(feats), flush=True)
    out = {
        "features": np.stack(feats),
        "y": np.asarray(labels, dtype=np.int64),
        "group": np.asarray(groups),
        "condition": np.asarray(conditions),
        "index": np.asarray(indices, dtype=np.int64),
    }
    np.savez_compressed("wildfake_spectral.npz", **out)
    print("wrote", os.path.getsize("wildfake_spectral.npz"), flush=True)


if __name__ == "__main__":
    main()
