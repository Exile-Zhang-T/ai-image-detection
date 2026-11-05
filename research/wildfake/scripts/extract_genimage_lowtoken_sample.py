"""Extract low-norm DINO tokens from a small GenImage external sample."""

from __future__ import annotations

import argparse
import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/Users/zhangjintong/HKUST/ai-image-detection/data/raw"
SYSTEMS = {
    "real": os.path.join(ROOT, "ImageNet_val", "validation-00000-of-00015.parquet"),
    "ADM": os.path.join(ROOT, "GenImage_ADM", "train-00000-of-00046.parquet"),
    "GLIDE": os.path.join(ROOT, "GenImage_glide", "train-00000-of-00021.parquet"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "genimage_lowtoken_sample.npz"),
    )
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device", device, flush=True)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    out = {}
    for name, path in SYSTEMS.items():
        pf = pq.ParquetFile(path)
        rows = []
        for batch in pf.iter_batches(batch_size=32, columns=["image"]):
            for i in range(batch.num_rows):
                rows.append(batch.column("image")[i].as_py()["bytes"])
                if len(rows) >= args.n:
                    break
            if len(rows) >= args.n:
                break
        means, low32 = [], []
        for start in range(0, len(rows), 32):
            ims = [
                Image.open(io.BytesIO(raw)).convert("RGB")
                for raw in rows[start:start + 32]
            ]
            inp = proc(images=ims, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.inference_mode():
                tokens = model(**inp).last_hidden_state[:, 1:].float()
                means.append(tokens.mean(1).cpu().numpy())
                order = torch.argsort(
                    torch.linalg.vector_norm(tokens, dim=-1), dim=1
                )
                idx = order[:, :32].unsqueeze(-1).expand(
                    -1, -1, tokens.shape[-1]
                )
                low32.append(tokens.gather(1, idx).mean(1).cpu().numpy())
            print(name, min(start + 32, len(rows)), "/", len(rows), flush=True)
        out[f"{name}_mean"] = np.concatenate(means, 0).astype(np.float32)
        out[f"{name}_low32"] = np.concatenate(low32, 0).astype(np.float32)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
