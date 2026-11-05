"""Extract local DINO patch-token statistics from the WildFake subset."""

from __future__ import annotations

import argparse
import io
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token_features(tokens, cls):
    """tokens: [256, 384], cls: [384]."""
    t = tokens.astype(np.float32)
    tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)
    norms = np.linalg.norm(t, axis=1)
    centered = t - t.mean(0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    eig = s**2 / max(1, len(t) - 1)
    eig = np.maximum(eig, 1e-12)
    p = eig / eig.sum()
    entropy = -np.sum(p * np.log(p))
    eff_rank = np.exp(entropy)
    participation = float(eig.sum() ** 2 / np.sum(eig**2))
    top1 = float(eig[0] / eig.sum())
    top5 = float(eig[:5].sum() / eig.sum())
    top10 = float(eig[:10].sum() / eig.sum())

    gram = tn @ tn.T
    sims = gram[np.triu_indices(len(t), 1)]
    side = int(round(np.sqrt(len(t))))
    assert side * side == len(t)
    grid = tn.reshape(side, side, -1)
    adj_h = np.sum(grid[:, :, :-1] * grid[:, :, 1:], axis=-1)
    adj_v = np.sum(grid[:, :-1] * grid[:, 1:], axis=-1)
    cls_n = cls / (np.linalg.norm(cls) + 1e-8)
    cls_sim = tn @ cls_n
    local_blocks = t.reshape(4, 4, 4, 4, -1).mean((1, 3))
    local_cv = float(local_blocks.std() / (np.abs(local_blocks).mean() + 1e-8))
    return np.asarray([
        norms.mean(), norms.std(), skew(norms), kurtosis(norms, fisher=True),
        t.std(0).mean(),
        top1, top5, top10, eff_rank, participation, entropy,
        sims.mean(), sims.std(), np.percentile(sims, 1), np.percentile(sims, 5),
        np.percentile(sims, 50), np.percentile(sims, 95), np.percentile(sims, 99),
        skew(sims), kurtosis(sims, fisher=True),
        adj_h.mean(), adj_h.std(), adj_v.mean(), adj_v.std(),
        cls_sim.mean(), cls_sim.std(), cls_sim.min(), cls_sim.max(),
        local_cv,
    ], dtype=np.float32)


FEATURE_NAMES = [
    "token_norm_mean", "token_norm_std", "token_norm_skew", "token_norm_kurt",
    "token_std_mean",
    "eig_top1", "eig_top5", "eig_top10", "eff_rank", "participation", "eig_entropy",
    "sim_mean", "sim_std", "sim_p1", "sim_p5", "sim_p50", "sim_p95", "sim_p99",
    "sim_skew", "sim_kurt",
    "adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std",
    "cls_sim_mean", "cls_sim_std", "cls_sim_min", "cls_sim_max",
    "local_norm_cv",
]


def load_image(path, canonical):
    im = Image.open(path).convert("RGB")
    if not canonical:
        return im
    im = im.resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--canonical", action="store_true")
    ap.add_argument("--model", default="facebook/dinov2-small")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    feats, means, clss = [], [], []
    for i in range(0, len(meta), args.batch):
        chunk = meta[i:i + args.batch]
        ims = [load_image(os.path.join(args.root, x["path"]), args.canonical) for x in chunk]
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            out = model(**inp).last_hidden_state.float().cpu().numpy()
        for row in out:
            cls, tokens = row[0], row[1:]
            feats.append(token_features(tokens, cls))
            means.append(tokens.mean(0))
            clss.append(cls)
        print("processed", min(i + args.batch, len(meta)), "/", len(meta), flush=True)
    out = {
        "features": np.stack(feats),
        "mean_tokens": np.stack(means),
        "cls": np.stack(clss),
        "feature_names": np.asarray(FEATURE_NAMES),
        "row_idx": np.asarray([x["row_idx"] for x in meta], dtype=np.int64),
        "group": np.asarray([x["group"] for x in meta]),
        "condition": np.asarray([x["condition"] for x in meta]),
        "y": np.asarray([x["y"] for x in meta], dtype=np.int64),
    }
    np.savez_compressed(args.out, **out)
    print("wrote", args.out, out["features"].shape)


if __name__ == "__main__":
    main()
