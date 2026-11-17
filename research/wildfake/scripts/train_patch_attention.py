"""Small PatchHead-style attention pooling head on frozen DINO tokens."""

from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from eval_wildfake import stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = ("styleGAN", "starGAN", "DF-GAN")


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(384, 64)
        self.att = nn.Linear(64, 1)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        h = F.gelu(self.proj(x))
        w = torch.softmax(self.att(h).squeeze(-1), dim=1)
        z = (w.unsqueeze(-1) * h).sum(1)
        return self.out(self.drop(z))


def train_one(tokens, y_train, y_test, tr, va, te, device, epochs=15):
    model = Head().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for epoch in range(epochs):
        model.train()
        order = np.random.RandomState(epoch).permutation(len(tr))
        for i in range(0, len(order), 64):
            idx = tr[order[i:i + 64]]
            xb = torch.from_numpy(tokens[idx].astype(np.float32)).to(device)
            yb = torch.from_numpy(y_train[idx]).to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            xv = torch.from_numpy(tokens[va].astype(np.float32)).to(device)
            pv = torch.softmax(model(xv), -1)[:, 1].cpu().numpy()
        auc = roc_auc_score(y_train[va], pv)
        if auc > best:
            best = auc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        xt = torch.from_numpy(tokens[te].astype(np.float32)).to(device)
        pt = torch.softmax(model(xt), -1)[:, 1].cpu().numpy()
    return float(roc_auc_score(y_test[te], pt)), float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=os.path.join(HERE, "results", "wildfake_patch_tokens.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_attention.json"))
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    z = np.load(args.tokens, allow_pickle=True)
    tokens = z["tokens"]
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tr, va, te = stratified_split(groups, conditions, 0)
    out = {"three_gan": {}, "cross_gan": {}}
    for heldout in GAN:
        train_gans = [g for g in GAN if g != heldout]
        trm = np.isin(np.arange(len(groups)), tr) & (
            (groups == "ffhq") | np.isin(groups, train_gans)
        )
        vam = np.isin(np.arange(len(groups)), va) & (
            (groups == "ffhq") | np.isin(groups, train_gans)
        )
        tem = np.isin(np.arange(len(groups)), te) & (
            (groups == "ffhq") | (groups == heldout)
        )
        ytr = np.isin(groups, train_gans).astype(np.int64)
        yte_lab = (groups == heldout).astype(np.int64)
        out["three_gan"][heldout] = train_one(
            tokens, ytr, yte_lab, np.flatnonzero(trm), np.flatnonzero(vam),
            np.flatnonzero(tem), device, args.epochs,
        )
        print("logo", heldout, out["three_gan"][heldout])
    # StyleGAN -> StarGAN and reverse, same FFHQ real source.
    for src, dst in (("styleGAN", "starGAN"), ("starGAN", "styleGAN")):
        trm = np.isin(np.arange(len(groups)), tr) & ((groups == "ffhq") | (groups == src))
        vam = np.isin(np.arange(len(groups)), va) & ((groups == "ffhq") | (groups == src))
        tem = np.isin(np.arange(len(groups)), te) & ((groups == "ffhq") | (groups == dst))
        y = (groups == src).astype(np.int64)
        ydst = (groups == dst).astype(np.int64)
        auc, val = train_one(
            tokens, y, ydst, np.flatnonzero(trm), np.flatnonzero(vam),
            np.flatnonzero(tem), device, args.epochs,
        )
        out["cross_gan"][f"{src}->{dst}"] = {"auroc": auc, "val_src": val}
        print("cross", src, dst, out["cross_gan"][f"{src}->{dst}"])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
