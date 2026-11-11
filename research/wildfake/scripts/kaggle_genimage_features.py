"""Extract CLIP-L10 + DINO features from Kaggle GenImage Conference."""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_DATA = os.path.expanduser(
    "~/.cache/kagglehub/datasets/antorbosuantu/genimage-conference/versions/1"
)


def canon(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--limit", type=int, default=300,
                    help="images per generator/split")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--version", choices=("d1", "d2"), default="d2")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "kaggle_genimage_features.npz"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(args.data, "split.csv"))))
    selected = defaultdict(list)
    wanted_splits = {x.strip() for x in args.splits.split(",") if x.strip()}
    for row in rows:
        if row["split"] not in wanted_splits:
            continue
        key = (row["generator"], row["split"])
        if len(selected[key]) < args.limit:
            selected[key].append(row)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dmodel = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    arrays = {}
    for (generator, split), group in selected.items():
        ims = []
        for row in group:
            path = os.path.join(args.data, row["path_" + args.version])
            ims.append(canon(Image.open(path)))
        clips, dinos = [], []
        for i in range(0, len(ims), 32):
            chunk = ims[i:i + 32]
            ci = cproc(images=chunk, return_tensors="pt")
            ci = {k: v.to(device) for k, v in ci.items()}
            di = dproc(images=chunk, return_tensors="pt")
            di = {k: v.to(device) for k, v in di.items()}
            with torch.inference_mode():
                co = cmodel(**ci, output_hidden_states=True)
                do = dmodel(**di)
            clips.append(co.hidden_states[10][:, 0].cpu().numpy())
            dinos.append(do.last_hidden_state[:, 1:].std(1).cpu().numpy())
        key = f"{generator}_{split}"
        arrays[key + "_l10"] = np.concatenate(clips, 0)
        arrays[key + "_dino"] = np.concatenate(dinos, 0)
        arrays[key + "_y"] = np.asarray(
            [int(row["label"]) for row in group], dtype=np.int64
        )
        print("done", generator, split, len(group), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
