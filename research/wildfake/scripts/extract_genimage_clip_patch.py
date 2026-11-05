"""Extract CLIP 7x7 patch statistics from the cached GenImage pixels."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from extract_clip_patch_features import feats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ("real", "biggan", "adm", "glide")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", default=os.path.join(HERE, "results", "raw_pixels_3shard_800.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "genimage_clip_patch_features.npz"))
    args = ap.parse_args()
    z = np.load(args.pixels, allow_pickle=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    out = {}
    for source in SOURCES:
        for shard in range(3):
            arr = z[f"{source}_{shard}"]
            vals = []
            for i in range(0, len(arr), 32):
                ims = [Image.fromarray(x) for x in arr[i:i + 32]]
                inp = proc(images=ims, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                with torch.inference_mode():
                    h = model(**inp, output_hidden_states=True).hidden_states[10].float().cpu().numpy()
                for row in h:
                    vals.append(feats(row[1:], row[0]))
                print(source, shard, min(i + 32, len(arr)), flush=True)
            out[f"{source}_{shard}"] = np.stack(vals)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
