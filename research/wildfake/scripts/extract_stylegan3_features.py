"""Extract CLIP/DINO features from the independent StyleGAN3 face package."""

from __future__ import annotations

import argparse
import io
import os
import zipfile

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--zip",
        default=os.path.join(
            HERE, "data", "external", "stylegan3",
            "real-vs-fake-faces-stylegan3.zip",
        ),
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "stylegan3_features.npz"),
    )
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dmodel = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    with zipfile.ZipFile(args.zip) as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".png", ".jpg", ".jpeg"))
            and ("fake" in n.lower() or "real" in n.lower())
        ]
        names.sort()
        if args.limit:
            names = names[:args.limit]
        l10, dino, means, low8, low16, low32, labels, paths = (
            [], [], [], [], [], [], [], []
        )
        for start in range(0, len(names), 32):
            batch_names = names[start:start + 32]
            ims = [
                Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                for name in batch_names
            ]
            ci = cproc(images=ims, return_tensors="pt")
            ci = {k: v.to(device) for k, v in ci.items()}
            di = dproc(images=ims, return_tensors="pt")
            di = {k: v.to(device) for k, v in di.items()}
            with torch.inference_mode():
                co = cmodel(**ci, output_hidden_states=True)
                do = dmodel(**di)
                l10.append(co.hidden_states[10][:, 0].float().cpu().numpy())
                tokens = do.last_hidden_state[:, 1:].float()
                means.append(tokens.mean(1).cpu().numpy())
                dino.append(tokens.std(1).cpu().numpy())
                norms = torch.linalg.vector_norm(tokens, dim=-1)
                order = torch.argsort(norms, dim=1)
                for k, target in ((8, low8), (16, low16), (32, low32)):
                    idx = order[:, :k].unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
                    target.append(
                        tokens.gather(1, idx).mean(1).cpu().numpy()
                    )
            for name in batch_names:
                labels.append(0 if "fake" in name.lower() else 1)
                paths.append(name)
            print("processed", min(start + 32, len(names)), "/", len(names),
                  flush=True)
    np.savez_compressed(
        args.out,
        l10=np.concatenate(l10, 0).astype(np.float32),
        dino=np.concatenate(dino, 0).astype(np.float32),
        mean_tokens=np.concatenate(means, 0).astype(np.float32),
        low8_mean=np.concatenate(low8, 0).astype(np.float32),
        low16_mean=np.concatenate(low16, 0).astype(np.float32),
        low32_mean=np.concatenate(low32, 0).astype(np.float32),
        y=np.asarray(labels, dtype=np.int64),
        path=np.asarray(paths),
    )
    print("wrote", args.out, len(labels))


if __name__ == "__main__":
    main()
