"""Extract low-norm DINO tokens from a small external ProGAN sample."""

from __future__ import annotations

import argparse
import io
import os
import zipfile

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = "/Users/zhangjintong/HKUST/ai-image-detection/data/raw/CNNDetection/progan_testset.zip"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "progan_lowtoken_sample.npz"),
    )
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device", device, flush=True)
    with zipfile.ZipFile(ZIP) as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".png", ".jpg", ".jpeg"))
            and ("/0_real/" in n or "/1_fake/" in n)
        ]
        real = sorted([n for n in names if "/0_real/" in n])[:args.n]
        fake = sorted([n for n in names if "/1_fake/" in n])[:args.n]
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    out = {}
    for group, members in (("real", real), ("fake", fake)):
        means, low32 = [], []
        with zipfile.ZipFile(ZIP) as zf:
            for start in range(0, len(members), 32):
                ims = [
                    Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                    for name in members[start:start + 32]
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
                print(group, min(start + 32, len(members)), "/", len(members),
                      flush=True)
        out[f"{group}_mean"] = np.concatenate(means, 0).astype(np.float32)
        out[f"{group}_low32"] = np.concatenate(low32, 0).astype(np.float32)
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
