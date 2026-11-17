"""Extract low-norm DINO token means for all WildFake rows."""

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
    data = {k: [] for k in (
        "index", "mean_tokens", "low8_mean", "low16_mean", "low32_mean",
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
                means = tokens.mean(1)
                norms = torch.linalg.vector_norm(tokens, dim=-1)
                order = torch.argsort(norms, dim=1)
                lows = {}
                for k in (8, 16, 32):
                    idx = order[:, :k].unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
                    lows[k] = tokens.gather(1, idx).mean(1)
            for j in range(batch.num_rows):
                data["index"].append(global_index)
                data["mean_tokens"].append(means[j].cpu().numpy())
                data["low8_mean"].append(lows[8][j].cpu().numpy())
                data["low16_mean"].append(lows[16][j].cpu().numpy())
                data["low32_mean"].append(lows[32][j].cpu().numpy())
                data["group"].append(str(batch.column("group")[j].as_py()))
                data["condition"].append(str(batch.column("condition")[j].as_py()))
                data["y"].append(
                    0 if str(batch.column("split")[j].as_py()).lower() == "fake"
                    else 1
                )
                global_index += 1
            print("processed", global_index, flush=True)
    out = {
        "index": np.asarray(data["index"], dtype=np.int64),
        "mean_tokens": np.stack(data["mean_tokens"]).astype(np.float32),
        "low8_mean": np.stack(data["low8_mean"]).astype(np.float32),
        "low16_mean": np.stack(data["low16_mean"]).astype(np.float32),
        "low32_mean": np.stack(data["low32_mean"]).astype(np.float32),
        "group": np.asarray(data["group"]),
        "condition": np.asarray(data["condition"]),
        "y": np.asarray(data["y"], dtype=np.int64),
    }
    np.savez_compressed("wildfake_dino_lowtoken.npz", **out)
    print("wrote", os.path.getsize("wildfake_dino_lowtoken.npz"), flush=True)


if __name__ == "__main__":
    main()
