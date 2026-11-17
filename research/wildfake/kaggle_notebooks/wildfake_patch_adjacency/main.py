"""Recompute corrected patch-grid adjacency statistics for all WildFake rows."""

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


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    rows = {k: [] for k in (
        "index", "adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std",
        "group", "condition", "y",
    )}
    global_index = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["image_bytes", "split", "group", "condition"],
        ):
            ims = [
                Image.open(io.BytesIO(batch.column("image_bytes")[i].as_py())).convert("RGB")
                for i in range(batch.num_rows)
            ]
            inp = proc(images=ims, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.inference_mode():
                tokens = model(**inp).last_hidden_state[:, 1:].float()
                tokens = tokens / (
                    torch.linalg.vector_norm(tokens, dim=-1, keepdim=True) + 1e-8
                )
                side = int(round(tokens.shape[1] ** 0.5))
                if side * side != tokens.shape[1]:
                    raise ValueError("unexpected non-square patch grid")
                grid = tokens.reshape(len(ims), side, side, -1)
                h = (grid[:, :, :-1] * grid[:, :, 1:]).sum(-1)
                v = (grid[:, :-1] * grid[:, 1:]).sum(-1)
                values = (
                    h.mean((1, 2)), h.std((1, 2), unbiased=False),
                    v.mean((1, 2)), v.std((1, 2), unbiased=False),
                )
            for j in range(batch.num_rows):
                rows["index"].append(global_index)
                for key, value in zip(
                    ("adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std"),
                    values,
                ):
                    rows[key].append(float(value[j].item()))
                rows["group"].append(str(batch.column("group")[j].as_py()))
                rows["condition"].append(str(batch.column("condition")[j].as_py()))
                rows["y"].append(
                    0 if str(batch.column("split")[j].as_py()).lower() == "fake"
                    else 1
                )
                global_index += 1
            print("processed", global_index, flush=True)
    out = {
        "index": np.asarray(rows["index"], dtype=np.int64),
        "adj_h_mean": np.asarray(rows["adj_h_mean"], dtype=np.float32),
        "adj_h_std": np.asarray(rows["adj_h_std"], dtype=np.float32),
        "adj_v_mean": np.asarray(rows["adj_v_mean"], dtype=np.float32),
        "adj_v_std": np.asarray(rows["adj_v_std"], dtype=np.float32),
        "group": np.asarray(rows["group"]),
        "condition": np.asarray(rows["condition"]),
        "y": np.asarray(rows["y"], dtype=np.int64),
    }
    np.savez_compressed("wildfake_patch_adjacency.npz", **out)
    print("wrote", os.path.getsize("wildfake_patch_adjacency.npz"), flush=True)


if __name__ == "__main__":
    main()
