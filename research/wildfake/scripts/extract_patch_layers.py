"""Extract DINO patch-token statistics from multiple transformer layers."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = (3, 6, 9, 12)


def token_features(tokens, cls):
    t = tokens.astype(np.float32)
    tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)
    norms = np.linalg.norm(t, axis=1)
    centered = t - t.mean(0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    eig = np.maximum(s**2 / max(1, len(t) - 1), 1e-12)
    p = eig / eig.sum()
    entropy = -np.sum(p * np.log(p))
    gram = tn @ tn.T
    sims = gram[np.triu_indices(len(t), 1)]
    side = int(round(np.sqrt(len(t))))
    assert side * side == len(t)
    grid = tn.reshape(side, side, -1)
    adj_h = np.sum(grid[:, :, :-1] * grid[:, :, 1:], axis=-1)
    adj_v = np.sum(grid[:, :-1] * grid[:, 1:], axis=-1)
    cls_n = cls / (np.linalg.norm(cls) + 1e-8)
    cls_sim = tn @ cls_n
    local = t.reshape(4, 4, 4, 4, -1).mean((1, 3))
    return np.asarray([
        norms.mean(), norms.std(), skew(norms), kurtosis(norms, fisher=True),
        t.std(0).mean(),
        float(eig[0] / eig.sum()), float(eig[:5].sum() / eig.sum()),
        float(eig[:10].sum() / eig.sum()), np.exp(entropy),
        float(eig.sum() ** 2 / np.sum(eig**2)), entropy,
        sims.mean(), sims.std(), np.percentile(sims, 1), np.percentile(sims, 5),
        np.percentile(sims, 50), np.percentile(sims, 95), np.percentile(sims, 99),
        skew(sims), kurtosis(sims, fisher=True),
        adj_h.mean(), adj_h.std(), adj_v.mean(), adj_v.std(),
        cls_sim.mean(), cls_sim.std(), cls_sim.min(), cls_sim.max(),
        float(local.std() / (np.abs(local).mean() + 1e-8)),
    ], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_layers.npz"))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    feats = []
    for i in range(0, len(meta), args.batch):
        chunk = meta[i:i + args.batch]
        ims = [Image.open(os.path.join(args.root, x["path"])).convert("RGB") for x in chunk]
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        hs = [h.float().cpu().numpy() for h in out.hidden_states]
        for b in range(len(chunk)):
            rows = []
            for layer in LAYERS:
                rows.append(token_features(hs[layer][b, 1:], hs[layer][b, 0]))
            feats.append(np.concatenate(rows))
        print("processed", min(i + args.batch, len(meta)), "/", len(meta), flush=True)
    out = {
        "features": np.stack(feats),
        "layers": np.asarray(LAYERS),
        "row_idx": np.asarray([x["row_idx"] for x in meta], dtype=np.int64),
        "group": np.asarray([x["group"] for x in meta]),
        "condition": np.asarray([x["condition"] for x in meta]),
        "y": np.asarray([x["y"] for x in meta], dtype=np.int64),
    }
    np.savez_compressed(args.out, **out)
    print("wrote", args.out, out["features"].shape)


if __name__ == "__main__":
    main()
