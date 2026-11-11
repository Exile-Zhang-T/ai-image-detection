"""Kaggle-side WildFake-Sample feature extraction."""

from __future__ import annotations

import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection

REPO = "buxtcodes/WildFake-Sample"
FILES = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]


def canon(value):
    image = Image.open(io.BytesIO(value)).convert("RGB")
    image = image.resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dmodel = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    clips, dinos = [], []
    labels, groups, families, conditions, dims = [], [], [], [], []
    seen = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["image_bytes", "split", "group", "category", "condition",
                     "family", "width", "height"],
        ):
            ims = [canon(batch.column("image_bytes")[i].as_py())
                   for i in range(batch.num_rows)]
            ci = cproc(images=ims, return_tensors="pt")
            ci = {k: v.to(device) for k, v in ci.items()}
            di = dproc(images=ims, return_tensors="pt")
            di = {k: v.to(device) for k, v in di.items()}
            with torch.inference_mode():
                co = cmodel(**ci, output_hidden_states=True)
                do = dmodel(**di)
            clips.append(co.hidden_states[10][:, 0].cpu().numpy())
            dinos.append(do.last_hidden_state[:, 1:].std(1).cpu().numpy())
            labels.extend([0 if str(x).lower() == "fake" else 1
                           for x in batch.column("split").to_pylist()])
            groups.extend(batch.column("group").to_pylist())
            families.extend(batch.column("family").to_pylist())
            conditions.extend(batch.column("condition").to_pylist())
            dims.extend(list(zip(batch.column("width").to_pylist(),
                                 batch.column("height").to_pylist())))
            seen += len(ims)
            print("processed", seen, flush=True)
    out = {
        "l10": np.concatenate(clips, 0).astype(np.float32),
        "dino": np.concatenate(dinos, 0).astype(np.float32),
        "y": np.asarray(labels, dtype=np.int64),
        "group": np.asarray(groups),
        "family": np.asarray(families),
        "condition": np.asarray(conditions),
        "dims": np.asarray(dims, dtype=np.int32),
    }
    np.savez_compressed("wildfake_features.npz", **out)
    print("wrote", os.path.getsize("wildfake_features.npz"), flush=True)


if __name__ == "__main__":
    main()
