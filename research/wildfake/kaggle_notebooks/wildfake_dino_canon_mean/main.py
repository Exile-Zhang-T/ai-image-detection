"""Canonical-input DINO mean-token cache for the full WildFake sample."""

from __future__ import annotations

import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

REPO = "buxtcodes/WildFake-Sample"
FILES = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]


def canonical(value: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(value)).convert("RGB")
    image = image.resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    means, clss, groups, conditions, indices, ys = [], [], [], [], [], []
    global_index = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["image_bytes", "split", "group", "condition"],
        ):
            ims = [
                canonical(batch.column("image_bytes")[i].as_py())
                for i in range(batch.num_rows)
            ]
            inp = proc(images=ims, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.inference_mode():
                out = model(**inp).last_hidden_state
                mean = out[:, 1:].mean(1).float().cpu().numpy()
                cls = out[:, 0].float().cpu().numpy()
            means.append(mean)
            clss.append(cls)
            for j in range(batch.num_rows):
                groups.append(str(batch.column("group")[j].as_py()))
                conditions.append(str(batch.column("condition")[j].as_py()))
                ys.append(
                    0 if str(batch.column("split")[j].as_py()).lower() == "fake"
                    else 1
                )
                indices.append(global_index)
                global_index += 1
            print("processed", global_index, flush=True)
    np.savez_compressed(
        "wildfake_dino_canon_mean.npz",
        mean_tokens=np.concatenate(means, axis=0).astype(np.float32),
        cls=np.concatenate(clss, axis=0).astype(np.float32),
        group=np.asarray(groups),
        condition=np.asarray(conditions),
        index=np.asarray(indices, dtype=np.int64),
        y=np.asarray(ys, dtype=np.int64),
    )
    print("wrote", os.path.getsize("wildfake_dino_canon_mean.npz"), flush=True)


if __name__ == "__main__":
    main()
