"""Kaggle CPU extraction of DINO patch-token statistics for all WildFake."""

from __future__ import annotations

import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import AutoImageProcessor, AutoModel

REPO = "buxtcodes/WildFake-Sample"
FILES = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]


def token_features(tokens, cls):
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
        float(eig[0] / eig.sum()), float(eig[:5].sum() / eig.sum()),
        float(eig[:10].sum() / eig.sum()), eff_rank, participation, entropy,
        sims.mean(), sims.std(), np.percentile(sims, 1), np.percentile(sims, 5),
        np.percentile(sims, 50), np.percentile(sims, 95), np.percentile(sims, 99),
        skew(sims), kurtosis(sims, fisher=True),
        adj_h.mean(), adj_h.std(), adj_v.mean(), adj_v.std(),
        cls_sim.mean(), cls_sim.std(), cls_sim.min(), cls_sim.max(), local_cv,
    ], dtype=np.float32)


def main():
    device = "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    feats, means, clss, ys, groups, conds, indices = [], [], [], [], [], [], []
    global_index = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=16,
            columns=["image_bytes", "split", "group", "condition"],
        ):
            ims = [
                Image.open(io.BytesIO(batch.column("image_bytes")[i].as_py())).convert("RGB")
                for i in range(batch.num_rows)
            ]
            inp = proc(images=ims, return_tensors="pt")
            with torch.inference_mode():
                out = model(**inp).last_hidden_state.float().cpu().numpy()
            for j, row in enumerate(out):
                cls, tokens = row[0], row[1:]
                feats.append(token_features(tokens, cls))
                means.append(tokens.mean(0))
                clss.append(cls)
                ys.append(0 if str(batch.column("split")[j].as_py()).lower()
                          == "fake" else 1)
                groups.append(str(batch.column("group")[j].as_py()))
                conds.append(str(batch.column("condition")[j].as_py()))
                indices.append(global_index)
                global_index += 1
            print("processed", global_index, flush=True)
    out = {
        "features": np.stack(feats),
        "mean_tokens": np.stack(means),
        "cls": np.stack(clss),
        "group": np.asarray(groups),
        "condition": np.asarray(conds),
        "index": np.asarray(indices, dtype=np.int64),
        "y": np.asarray(ys, dtype=np.int64),
    }
    np.savez_compressed("wildfake_patch_features.npz", **out)
    print("wrote", os.path.getsize("wildfake_patch_features.npz"), flush=True)


if __name__ == "__main__":
    main()
