"""Extract CLIP ViT patch-token statistics for the WildFake subset."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def feats(tokens, cls):
    t = tokens.astype(np.float32)
    tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)
    norms = np.linalg.norm(t, axis=1)
    s = np.linalg.svd(t - t.mean(0, keepdims=True), compute_uv=False)
    eig = np.maximum(s**2 / max(1, len(t) - 1), 1e-12)
    p = eig / eig.sum()
    ent = -np.sum(p * np.log(p))
    gram = tn @ tn.T
    sims = gram[np.triu_indices(len(t), 1)]
    side = int(round(np.sqrt(len(t))))
    assert side * side == len(t)
    grid = tn.reshape(side, side, -1)
    adj_h = np.sum(grid[:, :, :-1] * grid[:, :, 1:], axis=-1)
    adj_v = np.sum(grid[:, :-1] * grid[:, 1:], axis=-1)
    cn = cls / (np.linalg.norm(cls) + 1e-8)
    cs = tn @ cn
    return np.asarray([
        norms.mean(), norms.std(), skew(norms), kurtosis(norms, fisher=True),
        t.std(0).mean(), float(eig[0] / eig.sum()),
        float(eig[:5].sum() / eig.sum()), float(eig[:10].sum() / eig.sum()),
        np.exp(ent), float(eig.sum() ** 2 / np.sum(eig**2)), ent,
        sims.mean(), sims.std(), np.percentile(sims, 1), np.percentile(sims, 5),
        np.percentile(sims, 50), np.percentile(sims, 95), np.percentile(sims, 99),
        skew(sims), kurtosis(sims, fisher=True),
        adj_h.mean(), adj_h.std(), adj_v.mean(), adj_v.std(),
        cs.mean(), cs.std(), cs.min(), cs.max(),
    ], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_clip_patch_features.npz"))
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    out = []
    for i in range(0, len(meta), 16):
        chunk = meta[i:i + 16]
        ims = [Image.open(os.path.join(args.root, x["path"])).convert("RGB") for x in chunk]
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            h = model(**inp, output_hidden_states=True).hidden_states[10].float().cpu().numpy()
        for row in h:
            out.append(feats(row[1:], row[0]))
        print("processed", min(i + 16, len(meta)), "/", len(meta), flush=True)
    np.savez_compressed(
        args.out,
        features=np.stack(out),
        row_idx=np.asarray([x["row_idx"] for x in meta], dtype=np.int64),
        group=np.asarray([x["group"] for x in meta]),
        condition=np.asarray([x["condition"] for x in meta]),
        y=np.asarray([x["y"] for x in meta], dtype=np.int64),
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
