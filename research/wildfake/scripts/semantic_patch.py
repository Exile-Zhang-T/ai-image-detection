"""Relational structure of self-supervised patch tokens."""

from __future__ import annotations

import argparse
import io
import os
import sys
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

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
FEATURE_NAMES = [
    "patch_std",
    "patch_norm_mean",
    "patch_norm_std",
    "effective_rank",
    "eigen_entropy",
    "top_eigen_fraction",
    "local_cos_mean",
    "local_cos_std",
    "long_cos_mean",
    "long_cos_std",
    "cls_patch_cos_mean",
    "cls_patch_cos_std",
    "cls_mean_cos",
    "global_residual_mean",
    "global_residual_std",
]


def canonicalize(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def token_features(cls: np.ndarray, patches: np.ndarray) -> np.ndarray:
    # patches: (T, D), grid inferred as square.
    t, d = patches.shape
    side = int(round(np.sqrt(t)))
    h = patches.reshape(side, side, d).astype(np.float64)
    centered = patches - patches.mean(0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular ** 2
    p = power / max(power.sum(), 1e-12)
    effective_rank = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    eigen_entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(p)))
    top_fraction = float(p[0]) if len(p) else 0.0
    norms = np.linalg.norm(patches, axis=1)
    normed = patches / np.maximum(norms[:, None], 1e-8)
    local = []
    for dy, dx in ((0, 1), (1, 0)):
        a = normed.reshape(side, side, d)[:, : side - dx, :] if dx else normed.reshape(side, side, d)[:-dy, :, :]
        b = normed.reshape(side, side, d)[:, dx:, :] if dx else normed.reshape(side, side, d)[dy:, :, :]
        local.append(np.sum(a * b, axis=2).ravel())
    local = np.concatenate(local)
    long = []
    for dy, dx in ((0, 2), (2, 0), (2, 2)):
        a = normed.reshape(side, side, d)[:-dy or None, :-dx or None, :]
        b = normed.reshape(side, side, d)[dy:, dx:, :]
        long.append(np.sum(a * b, axis=2).ravel())
    long = np.concatenate(long)
    cls_unit = cls / max(np.linalg.norm(cls), 1e-8)
    cls_cos = normed @ cls_unit
    # A real-only linear predictor is fit later; here store simple proxies.
    return np.nan_to_num(np.asarray([
        float(patches.std(0).mean()),
        float(norms.mean()),
        float(norms.std()),
        effective_rank,
        eigen_entropy,
        top_fraction,
        float(local.mean()),
        float(local.std()),
        float(long.mean()),
        float(long.std()),
        float(cls_cos.mean()),
        float(cls_cos.std()),
        float(np.dot(cls_unit, normed.mean(0))),
        float(np.std(patches.mean(0))),
        float(np.std(patches.std(0))),
    ], dtype=np.float32), nan=0.0)


class PatchMeasure:
    def __init__(self, model_name: str = "facebook/dinov2-small"):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def batch(self, images: list[Image.Image], batch_size: int = 16):
        feats = []
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self.model(**inputs).last_hidden_state.cpu().numpy()
            for h in out:
                feats.append(token_features(h[0], h[1:]))
        return feats


def _path(source: str, shard: int) -> str | None:
    folder, template, _ = FILES[source]
    p = os.path.join(DATA_ROOTS[shard], folder, template.format(shard=shard))
    return p if os.path.exists(p) else None


def extract_cache(shards: Iterable[int], limit: int, sources: list[str], out: str):
    measure = PatchMeasure()
    arrays = {}
    for shard in shards:
        for source in sources:
            path = _path(source, shard)
            if path is None:
                print(f"[skip] {source} shard {shard}: missing", flush=True)
                continue
            buf, rows = [], []
            for i, sample in enumerate(
                iter_parquet(path, source=source, label=FILES[source][2], limit=limit)
            ):
                buf.append(canonicalize(sample.image))
                if len(buf) >= 16:
                    rows.extend(measure.batch(buf))
                    buf.clear()
                if (i + 1) % 100 == 0:
                    print(f"  {source} shard {shard}: {i + 1}/{limit}", flush=True)
            if buf:
                rows.extend(measure.batch(buf))
            arrays.setdefault(source, []).append(np.asarray(rows, dtype=np.float32))
            print(f"[done] {source} shard {shard}: {len(rows)}", flush=True)
    payload = {source + "_sem": np.concatenate(v, 0) for source, v in arrays.items()}
    payload["feature_names"] = np.asarray(FEATURE_NAMES)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **payload)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "semantic_patch.npz"))
    args = ap.parse_args()
    extract_cache(
        [int(x) for x in args.shards.split(",") if x.strip()],
        args.limit,
        [x.strip() for x in args.sources.split(",") if x.strip()],
        args.out,
    )


if __name__ == "__main__":
    main()
