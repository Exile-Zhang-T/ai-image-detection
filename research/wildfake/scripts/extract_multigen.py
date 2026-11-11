"""Extract CLIP-L10 + DINO patch-std features for additional GenImage families."""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))
from aidetect.data import iter_parquet  # noqa: E402
from aidetect.features.dino import DINOFeatureExtractor  # noqa: E402

DATA = os.path.join(ROOT, "ai-image-detection", "data", "raw")
FILES = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
    "vqdm": ("GenImage_VQDM", "train-00000-of-00032.parquet", 1),
    "midjourney": ("GenImage_MidJourney", "train-00000-of-00402.parquet", 1),
    "wukong": ("GenImage_wukong", "train-00000-of-00157.parquet", 1),
}
TEMPLATES = {
    "real": "validation-{shard:05d}-of-00015.parquet",
    "biggan": "train-{shard:05d}-of-00008.parquet",
    "adm": "train-{shard:05d}-of-00046.parquet",
    "glide": "train-{shard:05d}-of-00021.parquet",
    "vqdm": "train-{shard:05d}-of-00032.parquet",
    "midjourney": "train-{shard:05d}-of-00402.parquet",
    "wukong": "train-{shard:05d}-of-00157.parquet",
}
ROOTS = {
    0: DATA,
    1: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
    2: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
}


def canon(image):
    im = image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--sources", default="real,biggan,adm,glide,vqdm,midjourney,wukong")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_features.npz"))
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dino = DINOFeatureExtractor()
    arrays = {}
    for source in [x.strip() for x in args.sources.split(",") if x.strip()]:
        folder, _, label = FILES[source]
        fname = TEMPLATES[source].format(shard=args.shard)
        path = os.path.join(ROOTS[args.shard], folder, fname)
        if not os.path.exists(path):
            print("[skip]", source, path, flush=True)
            continue
        ims = [canon(s.image) for s in iter_parquet(
            path, source=source, label=label,
            limit=args.limit,
        )]
        l10 = []
        for i in range(0, len(ims), 32):
            inp = cproc(images=ims[i:i + 32], return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.no_grad():
                out = cmodel(**inp, output_hidden_states=True)
            l10.append(out.hidden_states[10][:, 0].cpu().numpy())
        d = dino.extract(ims, batch_size=32)["dino_patch_std"]
        arrays[source + "_l10"] = np.concatenate(l10, 0)
        arrays[source + "_dino_patch_std"] = d
        print("done", source, len(ims), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
