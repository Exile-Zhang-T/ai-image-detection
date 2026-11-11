"""Depth–texture factorization probes.

Depth Anything is used as a measurement device.  We extract scene-level
statistics rather than a learned classifier:

    depth slope / planarity
    image-edge vs depth-edge coupling
    texture vs depth coupling in smooth image regions
    Lambertian shading residual from depth-derived normals
    depth-map consistency under horizontal flip

The last item is a control on the depth estimator itself.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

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
    "vqdm": ("GenImage_VQDM", "train-{shard:05d}-of-00032.parquet", 1),
    "midjourney": ("GenImage_MidJourney", "train-{shard:05d}-of-00402.parquet", 1),
    "wukong": ("GenImage_wukong", "train-{shard:05d}-of-00157.parquet", 1),
}

FEATURE_NAMES = [
    "depth_iqr",
    "depth_tv",
    "depth_grad_mean",
    "depth_grad_p90",
    "edge_corr",
    "texture_depth_corr",
    "smooth_texture_depth_corr",
    "planarity_median",
    "planarity_p90",
    "shading_r2",
    "shading_rmse",
    "normal_texture_corr",
    "color_depth_corr",
    "depth_entropy",
    "flip_corr",
    "flip_mae",
    "light_dispersion",
    "texture_energy",
]


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 8 or np.std(a[good]) < 1e-10 or np.std(b[good]) < 1e-10:
        return 0.0
    return float(np.corrcoef(a[good], b[good])[0, 1])


def normalize_depth(d: np.ndarray) -> np.ndarray:
    q25, q75 = np.percentile(d, [25, 75])
    scale = max(float(q75 - q25), 1e-6)
    return np.clip((d - np.median(d)) / scale, -5.0, 5.0)


def _plane_planarity(d: np.ndarray, patch: int = 16) -> tuple[float, float]:
    values: list[float] = []
    h, w = d.shape
    for y in range(0, h - patch + 1, patch):
        for x in range(0, w - patch + 1, patch):
            p = d[y:y + patch, x:x + patch]
            sd = float(p.std())
            if sd < 1e-8:
                values.append(0.0)
                continue
            yy, xx = np.mgrid[0:patch, 0:patch]
            a = np.c_[xx.ravel(), yy.ravel(), np.ones(patch * patch)]
            coef = np.linalg.lstsq(a, p.ravel(), rcond=None)[0]
            residual = p.ravel() - a @ coef
            values.append(float(np.sqrt(np.mean(residual ** 2)) / sd))
    if not values:
        return 0.0, 0.0
    return float(np.median(values)), float(np.quantile(values, 0.90))


def _shading_fit(
    gray: np.ndarray,
    depth: np.ndarray,
    texture: np.ndarray,
) -> tuple[float, float, float]:
    dx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    normals = np.dstack([-dx, -dy, np.ones_like(depth)])
    normals /= np.maximum(
        np.linalg.norm(normals, axis=2, keepdims=True), 1e-8
    )
    # Texture edges are not Lambertian shading. Keep only smooth image areas.
    mask = texture <= np.quantile(texture, 0.45)
    mask &= gray < 0.98
    if mask.sum() < 64:
        return 0.0, 1.0, 0.0
    design = np.c_[normals[mask], np.ones(mask.sum())]
    target = gray[mask]
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
    rmse = float(np.sqrt(np.mean((target - pred) ** 2)))
    light = coef[:3] / max(np.linalg.norm(coef[:3]), 1e-8)
    return float(r2), rmse, float(light[0] * 0 + light[1] * 0 + light[2])


def _quadrant_light_dispersion(
    gray: np.ndarray,
    depth: np.ndarray,
    texture: np.ndarray,
) -> float:
    h, w = gray.shape
    dirs: list[np.ndarray] = []
    for y0, y1 in ((0, h // 2), (h // 2, h)):
        for x0, x1 in ((0, w // 2), (w // 2, w)):
            g = gray[y0:y1, x0:x1]
            d = depth[y0:y1, x0:x1]
            t = texture[y0:y1, x0:x1]
            r2, _, _ = _shading_fit(g, d, t)
            if r2 < 0.02:
                continue
            dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
            n = np.dstack([-dx, -dy, np.ones_like(d)])
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)
            mask = (t <= np.quantile(t, 0.45)) & (g < 0.98)
            if mask.sum() < 32:
                continue
            a = np.c_[n[mask], np.ones(mask.sum())]
            coef, *_ = np.linalg.lstsq(a, g[mask], rcond=None)
            light = coef[:3]
            norm = np.linalg.norm(light)
            if norm > 1e-8:
                dirs.append(light / norm)
    if len(dirs) < 2:
        return 0.0
    cosines = []
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cosines.append(float(np.dot(dirs[i], dirs[j])))
    return float(np.mean(cosines))


def image_stats(
    image: Image.Image,
    depth: np.ndarray,
    flip_depth: np.ndarray,
    size: int = 192,
) -> np.ndarray:
    rgb = np.asarray(
        image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    gray = rgb.mean(axis=2)
    d = cv2.resize(depth.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    df = cv2.resize(flip_depth.astype(np.float32), (size, size),
                    interpolation=cv2.INTER_CUBIC)
    d = normalize_depth(d)
    # The second prediction was made on a mirrored input. Mirror it back
    # before comparing it with the original depth map.
    df = np.fliplr(normalize_depth(df))

    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    dm = np.sqrt(dx * dx + dy * dy)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    tex = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    texture = cv2.blur(tex * tex, (7, 7))
    smooth = gm <= np.quantile(gm, 0.50)
    chan_range = rgb.max(axis=2) - rgb.min(axis=2)
    saturation_grad = np.sqrt(
        cv2.Sobel(chan_range, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(chan_range, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )

    planarity = _plane_planarity(d)
    shading_r2, shading_rmse, _ = _shading_fit(gray, d, texture)
    # Depth-derived normal tilt; this is geometry, not raw texture energy.
    normal_tilt = np.sqrt(dx * dx + dy * dy)
    hist = np.histogram(d, bins=32, range=(-3.0, 3.0))[0].astype(np.float64)
    hp = hist / max(hist.sum(), 1.0)
    entropy = float(-np.sum(hp[hp > 0] * np.log(hp[hp > 0])) / np.log(len(hp)))
    flip_corr = safe_corr(d, df)
    flip_mae = float(np.mean(np.abs(d - df)) / max(np.std(d), 1e-6))
    features = np.asarray(
        [
            float(np.percentile(d, 75) - np.percentile(d, 25)),
            float(np.mean(np.abs(dx) + np.abs(dy))),
            float(dm.mean()),
            float(np.quantile(dm, 0.90)),
            safe_corr(gm, dm),
            safe_corr(texture, dm),
            safe_corr(texture[smooth], dm[smooth]),
            planarity[0],
            planarity[1],
            shading_r2,
            shading_rmse,
            safe_corr(texture, normal_tilt),
            safe_corr(saturation_grad, dm),
            entropy,
            flip_corr,
            flip_mae,
            _quadrant_light_dispersion(gray, d, texture),
            float(np.median(texture)),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


class DepthMeasure:
    def __init__(self, model_name: str) -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = DepthAnythingForDepthEstimation.from_pretrained(
            model_name
        ).to(self.device).eval()

    def batch(
        self,
        images: list[Image.Image],
        batch_size: int = 8,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        original, flipped = [], []
        # The DPT processor does not pad variable-size images.  Process each
        # image separately; this keeps the model input well-defined across
        # mixed ImageNet/GenImage aspect ratios.
        for im in images:
            flip = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            inputs = self.processor(images=[im, flip], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                pred = self.model(**inputs).predicted_depth.cpu().numpy()
            original.append(pred[0])
            flipped.append(pred[1])
        return original, flipped


def _path(source: str, shard: int) -> str | None:
    folder, template, _ = FILES[source]
    p = os.path.join(DATA_ROOTS[shard], folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(
    shards: Iterable[int],
    limit: int,
    sources: list[str],
    out: str,
    model_name: str,
) -> None:
    measure = DepthMeasure(model_name)
    arrays: dict[str, list[np.ndarray]] = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            buf: list[Image.Image] = []
            rows: list[np.ndarray] = []
            total = 0
            for sample in iter_parquet(
                path, source=source, label=FILES[source][2], limit=limit
            ):
                # Shared canonical input for the depth measurement as well.
                buf.append(canonicalize(sample.image))
                if len(buf) >= 8:
                    depths, flips = measure.batch(buf)
                    rows.extend(
                        image_stats(im, d, f)
                        for im, d, f in zip(buf, depths, flips)
                    )
                    total += len(buf)
                    buf.clear()
                    if total % 100 < 8:
                        print(f"  {source} shard {shard}: {total}/{limit}", flush=True)
            if buf:
                depths, flips = measure.batch(buf)
                rows.extend(
                    image_stats(im, d, f)
                    for im, d, f in zip(buf, depths, flips)
                )
                total += len(buf)
            arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
            print(f"[done] {source} shard {shard}: {total} rows", flush=True)
    payload = {}
    for source, blocks in arrays.items():
        payload[source + "_depth"] = np.concatenate(blocks, axis=0)
    payload["feature_names"] = np.asarray(FEATURE_NAMES)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "depth_factorization.npz"))
    args = ap.parse_args()
    shards = [int(x) for x in args.shards.split(",") if x.strip()]
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    extract_cache(shards, args.limit, sources, args.out, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
