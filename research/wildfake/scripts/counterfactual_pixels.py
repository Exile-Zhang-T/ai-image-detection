"""Image-level counterfactual view training on canonical pixels."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from deep_cnn import make_model  # noqa: E402

MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)


def tensor(x):
    return torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0


def transform_batch(x: torch.Tensor, rng: np.random.RandomState) -> torch.Tensor:
    """Differentiable/simple pixel views; no label-dependent choices."""
    kind = int(rng.randint(0, 4))
    if kind == 0:
        small = F.interpolate(x, scale_factor=0.5, mode="bilinear",
                              align_corners=False)
        return F.interpolate(small, size=x.shape[-2:], mode="bilinear",
                             align_corners=False)
    if kind == 1:
        k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]],
                         dtype=torch.float32, device=x.device)
        k = (k / k.sum()).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        return F.conv2d(x, k, padding=1, groups=3)
    if kind == 2:
        gamma = 0.9 if rng.rand() < 0.5 else 1.1
        return torch.clamp(x ** gamma, 0, 1)
    # Mild channel/temperature shift.
    gain = torch.tensor([1.03, 1.0, 0.97], device=x.device).view(1, 3, 1, 1)
    return torch.clamp(x * gain, 0, 1)


def evaluate(model, xrte, fake, y, device):
    model.eval()
    with torch.no_grad():
        x = tensor(np.r_[xrte, fake]).to(device)
        p = torch.sigmoid(model(((x - MEAN.to(device)) / STD.to(device)))).cpu().numpy()
    return float(roc_auc_score(y, p))


def eval_tta(model, xrte, fake, y, device, seed):
    p = []
    with torch.no_grad():
        x = tensor(np.r_[xrte, fake]).to(device)
        x = (x - MEAN.to(device)) / STD.to(device)
        p.append(torch.sigmoid(model(x)).cpu().numpy())
        rng = np.random.RandomState(seed + 401)
        for _ in range(4):
            xt = transform_batch(tensor(np.r_[xrte, fake]), rng).to(device)
            xt = (xt - MEAN.to(device)) / STD.to(device)
            p.append(torch.sigmoid(model(xt)).cpu().numpy())
    return float(roc_auc_score(y, np.mean(p, axis=0)))


def train_one(r, g, a, l, seed, device, mode):
    rng = np.random.RandomState(seed)
    ri = rng.permutation(len(r))
    gi = rng.permutation(len(g))
    rtr, rva, rte = ri[:len(r) // 2], ri[len(r) // 2:int(len(r) * .65)], ri[int(len(r) * .65):]
    gtr, gva, gte = gi[:len(g) // 2], gi[len(g) // 2:int(len(g) * .65)], gi[int(len(g) * .65):]
    xtr = tensor(np.r_[r[rtr], g[gtr]])
    ytr = torch.tensor(np.r_[np.zeros(len(rtr)), np.ones(len(gtr))], dtype=torch.float32)
    xva = tensor(np.r_[r[rva], g[gva]])
    yva = torch.tensor(np.r_[np.zeros(len(rva)), np.ones(len(gva))], dtype=torch.float32)
    model = make_model(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    ds = TensorDataset(xtr, ytr)
    best = (-1.0, None)
    for epoch in range(8):
        model.train()
        for xb, yb in DataLoader(ds, batch_size=32, shuffle=True):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(((xb - MEAN.to(device)) / STD.to(device))).squeeze(1)
            loss = lossf(logits, yb)
            if mode in ("pair", "consistency"):
                # Same image, a physically plausible alternative view.
                xp = transform_batch(xb.cpu(), rng).to(device)
                lp = model(((xp - MEAN.to(device)) / STD.to(device))).squeeze(1)
                loss = loss + 0.5 * lossf(lp, yb)
                if mode == "consistency":
                    loss = loss + 0.5 * ((logits - lp) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(((xva.to(device) - MEAN.to(device)) / STD.to(device)))).cpu().numpy()
        auc = roc_auc_score(yva.numpy(), pv)
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    out = {}
    targets = (("biggan", g, gte), ("adm", a, np.arange(len(a))),
               ("glide", l, np.arange(len(l))))
    for target, fake, idx in targets:
        xrte = r[rte]
        y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
        out[target] = {
            "clean": evaluate(model, xrte, fake[idx], y, device),
            "tta": eval_tta(model, xrte, fake[idx], y, device, seed),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "raw_pixels_3shard_300.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "counterfactual_pixels.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    runs = {"clean": {}, "pair": {}, "consistency": {}}
    for mode in runs:
        for s in range(3):
            runs[mode][s] = []
            for seed in range(args.seeds):
                print(mode, "shard", s, "seed", seed, flush=True)
                runs[mode][s].append(train_one(
                    z[f"real_{s}"], z[f"biggan_{s}"], z[f"adm_{s}"],
                    z[f"glide_{s}"], seed, device, mode,
                ))
    summary = {}
    print(f"{'mode':12s} {'target':8s} {'clean':>8s} {'tta':>8s}  shards(clean)")
    for mode, by_shard in runs.items():
        summary[mode] = {}
        for target in ("biggan", "adm", "glide"):
            clean_means = [float(np.mean([x[target]["clean"] for x in by_shard[s]]))
                           for s in range(3)]
            tta_means = [float(np.mean([x[target]["tta"] for x in by_shard[s]]))
                         for s in range(3)]
            summary[mode][target] = {
                "clean_mean": float(np.mean(clean_means)),
                "tta_mean": float(np.mean(tta_means)),
                "clean_shards": clean_means,
                "tts_shards": tta_means,
            }
            print(f"{mode:12s} {target:8s} {summary[mode][target]['clean_mean']:8.4f} "
                  f"{summary[mode][target]['tta_mean']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in clean_means)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
