"""Cache full DINO patch tokens for the local WildFake subset."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_tokens.npz"))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    tokens, clss = [], []
    for i in range(0, len(meta), args.batch):
        chunk = meta[i:i + args.batch]
        ims = [Image.open(os.path.join(args.root, x["path"])).convert("RGB") for x in chunk]
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            out = model(**inp).last_hidden_state.float().cpu()
        tokens.append(out[:, 1:].to(torch.float16).numpy())
        clss.append(out[:, 0].numpy())
        print("processed", min(i + args.batch, len(meta)), "/", len(meta), flush=True)
    np.savez_compressed(
        args.out,
        tokens=np.concatenate(tokens),
        cls=np.concatenate(clss),
        row_idx=np.asarray([x["row_idx"] for x in meta], dtype=np.int64),
        group=np.asarray([x["group"] for x in meta]),
        condition=np.asarray([x["condition"] for x in meta]),
        y=np.asarray([x["y"] for x in meta], dtype=np.int64),
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
