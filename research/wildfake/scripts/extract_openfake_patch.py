"""Extract DINO patch-token statistics from local OpenFake parquet files."""

from __future__ import annotations

import argparse
import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.stats import kurtosis, skew
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token_features(tokens, cls):
    t = tokens.astype(np.float32)
    tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)
    norms = np.linalg.norm(t, axis=1)
    s = np.linalg.svd(t - t.mean(0, keepdims=True), compute_uv=False)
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


def process(path, proc, model, device):
    feats, means, clss, ys, models = [], [], [], [], []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=16, columns=["image", "label", "model"]):
        ims = []
        for i in range(batch.num_rows):
            raw = batch.column("image")[i].as_py()["bytes"]
            ims.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            out = model(**inp).last_hidden_state.float().cpu().numpy()
        for j, row in enumerate(out):
            feats.append(token_features(row[1:], row[0]))
            means.append(row[1:].mean(0))
            clss.append(row[0])
            ys.append(0 if str(batch.column("label")[j].as_py()).lower() == "real" else 1)
            models.append(str(batch.column("model")[j].as_py()))
        print("processed", len(feats), flush=True)
    return (np.stack(feats), np.stack(means), np.stack(clss),
            np.asarray(ys, dtype=np.int64), np.asarray(models))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(HERE, "data", "openfake", "train-00000-of-00002.parquet"))
    ap.add_argument("--train2", default=os.path.join(HERE, "data", "openfake", "train-00001-of-00002.parquet"))
    ap.add_argument("--test", default=os.path.join(HERE, "data", "openfake", "test-00000-of-00001.parquet"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_patch_features.npz"))
    ap.add_argument("--model", default="facebook/dinov2-small")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    out = {}
    for split, paths in (
        ("train", [args.train] + ([args.train2] if args.train2 else [])),
        ("test", [args.test]),
    ):
        parts = [process(path, proc, model, device) for path in paths]
        f = np.concatenate([p[0] for p in parts])
        m = np.concatenate([p[1] for p in parts])
        c = np.concatenate([p[2] for p in parts])
        y = np.concatenate([p[3] for p in parts])
        mod = np.concatenate([p[4] for p in parts])
        out[f"{split}_features"] = f
        out[f"{split}_mean"] = m
        out[f"{split}_cls"] = c
        out[f"{split}_y"] = y
        out[f"{split}_model"] = mod
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
