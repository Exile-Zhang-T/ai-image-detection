"""Extract DINO patch-token statistics from cached GenImage raw pixels."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from extract_patch_features import token_features

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ("real", "biggan", "adm", "glide")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", default=os.path.join(HERE, "results", "raw_pixels_3shard_800.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "genimage_patch_features.npz"))
    ap.add_argument("--model", default="facebook/dinov2-small")
    args = ap.parse_args()
    z = np.load(args.pixels, allow_pickle=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    out = {}
    for source in SOURCES:
        for shard in range(3):
            arr = z[f"{source}_{shard}"]
            feats = []
            for i in range(0, len(arr), 32):
                ims = [Image.fromarray(x) for x in arr[i:i + 32]]
                inp = proc(images=ims, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                with torch.inference_mode():
                    h = model(**inp).last_hidden_state.float().cpu().numpy()
                for row in h:
                    feats.append(token_features(row[1:], row[0]))
                print(source, shard, min(i + 32, len(arr)), "/", len(arr), flush=True)
            out[f"{source}_{shard}"] = np.stack(feats)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
