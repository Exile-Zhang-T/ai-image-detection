"""Shard-adversarial MLP on frozen CLIP/DINO features."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
FAMILIES = ("biggan", "vqdm", "midjourney", "wukong")


class RevGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class Net(nn.Module):
    def __init__(self, d, adv=False):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2))
        self.label = nn.Linear(256, 1)
        self.adv = adv
        self.shard = nn.Linear(256, 2) if adv else None

    def forward(self, x, lam=1.0):
        h = self.enc(x)
        y = self.label(h).squeeze(1)
        s = None
        if self.adv:
            s = self.shard(RevGrad.apply(h, lam))
        return y, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "shard_adversarial.json"))
    args = ap.parse_args()
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    caches = {
        0: np.load(os.path.join(HERE, "results", "multigen_features.npz")),
        1: {
            "vqdm": np.load(os.path.join(HERE, "results", "multigen_shard1.npz")),
            "midjourney": np.load(os.path.join(HERE, "results", "multigen_mj_shard1.npz")),
            "wukong": np.load(os.path.join(HERE, "results", "multigen_wukong_shard1.npz")),
        },
        2: {
            "vqdm": np.load(os.path.join(HERE, "results", "multigen_shard2_features.npz")),
            "midjourney": np.load(os.path.join(HERE, "results", "multigen_mj_shard2.npz")),
            "wukong": np.load(os.path.join(HERE, "results", "multigen_wukong_shard2.npz")),
        },
    }

    def main_block(source, shard):
        start = shard * (4000 if source == "biggan" else 3000)
        sl = slice(start, start + 300)
        return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]

    def extra_block(source, shard):
        z = caches[0] if shard == 0 else caches[shard][source]
        return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]

    def get(source, shard):
        return main_block(source, shard) if source in ("real", "biggan") else extra_block(source, shard)

    # Source shards 0+1; target shard 2.
    xs, ys, ss = [], [], []
    for shard in (0, 1):
        for source in ("real",) + FAMILIES:
            x = get(source, shard)
            xs.append(x)
            ys.append(np.zeros(300) if source == "real" else np.ones(300))
            ss.append(np.full(300, shard))
    xs, ys, ss = np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)
    target = {"adm": main_block("adm", 2), "glide": main_block("glide", 2)}
    rtest = main_block("real", 2)
    runs = {"source_mlp": {}, "adversarial": {}}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(xs))
        tr, va = idx[:int(.75 * len(idx))], idx[int(.75 * len(idx)):]
        sc = StandardScaler().fit(xs[tr])
        xtr = torch.tensor(sc.transform(xs[tr]), dtype=torch.float32)
        ytr = torch.tensor(ys[tr], dtype=torch.float32)
        str_ = torch.tensor(ss[tr], dtype=torch.long)
        xva = torch.tensor(sc.transform(xs[va]), dtype=torch.float32)
        yva = ys[va]
        for name, adv in (("source_mlp", False), ("adversarial", True)):
            torch.manual_seed(seed)
            model = Net(xs.shape[1], adv=adv)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
            best = (-1, None)
            for epoch in range(args.epochs):
                model.train()
                perm = torch.randperm(len(xtr))
                for st in range(0, len(perm), 128):
                    j = perm[st:st + 128]
                    logits, shard_logits = model(xtr[j], lam=0.5)
                    loss = F.binary_cross_entropy_with_logits(logits, ytr[j])
                    if adv:
                        loss = loss + 0.5 * F.cross_entropy(shard_logits, str_[j])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(model(xva)[0]).numpy()
                auc = roc_auc_score(yva, pv)
                if auc > best[0]:
                    best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()})
            model.load_state_dict(best[1])
            model.eval()
            for target_name, fake in target.items():
                x = np.r_[rtest, fake]
                y = np.r_[np.zeros(len(rtest)), np.ones(len(fake))]
                with torch.no_grad():
                    p = torch.sigmoid(model(torch.tensor(sc.transform(x), dtype=torch.float32))[0]).numpy()
                runs[name].setdefault(target_name, []).append(float(roc_auc_score(y, p)))
    summary = {}
    print(f"{'model':15s} {'ADM':>8s} {'GLIDE':>8s}")
    for name, row in runs.items():
        summary[name] = {
            k: {"mean": float(np.mean(v)), "values": v} for k, v in row.items()
        }
        print(f"{name:15s} {summary[name]['adm']['mean']:8.4f} "
              f"{summary[name]['glide']['mean']:8.4f}")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
