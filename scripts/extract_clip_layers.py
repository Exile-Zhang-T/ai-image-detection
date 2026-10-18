"""Extract CLIP features from several transformer layers in one pass.

The final layer is optimised for image-text alignment; intermediate layers may
retain more low-level evidence. We measure where cross-generator transfer lives.
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0, 3000),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1, 4000),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1, 3000),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1, 3000),
    "vqdm": ("GenImage_VQDM", "train-00000-of-00032.parquet", 1, 3000),
    "midjourney": ("GenImage_MidJourney", "train-00000-of-00402.parquet", 1, 3000),
    "wukong": ("GenImage_wukong", "train-00000-of-00157.parquet", 1, 3000),
}
LAYERS = [4, 6, 8, 10, 12]


def canonicalize(im, size=128, quality=90):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "features_clip_layers.npz"))
    ap.add_argument("--layers", default="4,6,8,10,12")
    ap.add_argument("--flip", action="store_true", help="extract from horizontally flipped images")
    ap.add_argument("--sources", default="real,biggan,adm,glide,vqdm,midjourney,wukong")
    ap.add_argument("--data-root", default=DATA)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()
    global LAYERS
    LAYERS = [int(x) for x in args.layers.split(",") if x.strip()]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    keys = []
    for L in LAYERS:
        keys += [f"l{L}", f"l{L}_patch_mean", f"l{L}_patch_std"]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    arrays = {f"{src}_{k}": [] for src in sources for k in keys}

    for name in sources:
        folder, fname, label, limit = SHARDS[name]
        actual = fname.replace("00000", f"{args.shard_index:05d}")
        path = os.path.join(args.data_root, folder, actual)
        if not os.path.exists(path):
            print(f"[skip] {name}: {path} not found", flush=True)
            continue
        buf, ys, n = [], [], 0
        for s in iter_parquet(path, source=name, label=label, limit=limit):
            im = canonicalize(s.image)
            if args.flip:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            buf.append(im); ys.append(label); n += 1
            if len(buf) >= 32:
                with torch.no_grad():
                    inp = proc(images=buf, return_tensors="pt")
                    inp = {k: v.to(device) for k, v in inp.items()}
                    out = model(**inp, output_hidden_states=True)
                for L in LAYERS:
                    h = out.hidden_states[L].cpu().numpy()
                    arrays[f"{name}_l{L}"].append(h[:, 0])
                    arrays[f"{name}_l{L}_patch_mean"].append(h[:, 1:].mean(1))
                    arrays[f"{name}_l{L}_patch_std"].append(h[:, 1:].std(1))
                buf.clear()
                if n % 512 < 32:
                    print(f"  {name}: {n}", flush=True)
        if buf:
            with torch.no_grad():
                inp = proc(images=buf, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                out = model(**inp, output_hidden_states=True)
            for L in LAYERS:
                h = out.hidden_states[L].cpu().numpy()
                arrays[f"{name}_l{L}"].append(h[:, 0])
                arrays[f"{name}_l{L}_patch_mean"].append(h[:, 1:].mean(1))
                arrays[f"{name}_l{L}_patch_std"].append(h[:, 1:].std(1))
            buf.clear()
        arrays[f"{name}_y"] = [np.asarray(ys)]
        print(name, "done", n, flush=True)

    out = {k: np.concatenate(v, 0) for k, v in arrays.items()}
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
