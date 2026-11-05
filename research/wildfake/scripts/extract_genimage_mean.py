"""Cache DINO mean tokens for the GenImage raw-pixel shards."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ("real", "biggan", "adm", "glide")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", default=os.path.join(HERE, "results", "raw_pixels_3shard_800.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "genimage_mean_features.npz"))
    args = ap.parse_args()
    z = np.load(args.pixels, allow_pickle=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    out = {}
    for source in SOURCES:
        for shard in range(3):
            arr = z[f"{source}_{shard}"]
            means, clss = [], []
            for i in range(0, len(arr), 32):
                ims = [Image.fromarray(x) for x in arr[i:i + 32]]
                inp = proc(images=ims, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                with torch.inference_mode():
                    h = model(**inp).last_hidden_state.float().cpu().numpy()
                means.append(h[:, 1:].mean(1))
                clss.append(h[:, 0])
            out[f"{source}_{shard}_mean"] = np.concatenate(means)
            out[f"{source}_{shard}_cls"] = np.concatenate(clss)
            print(source, shard, flush=True)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
