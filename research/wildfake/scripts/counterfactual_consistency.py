"""Counterfactual-view MLP screen on frozen semantic and response features."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
LIMIT = 800


def clip_block(c, source, shard):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + LIMIT)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def response_block(r, source, shard):
    return r[source + "_resp"][shard * LIMIT:(shard + 1) * LIMIT]


class MLP(nn.Module):
    def __init__(self, d_clip: int, d_resp: int, mode: str):
        super().__init__()
        self.clip = nn.Sequential(nn.Linear(d_clip, 128), nn.ReLU(), nn.Dropout(0.2))
        self.resp = nn.Sequential(nn.Linear(d_resp, 64), nn.ReLU(), nn.Dropout(0.2))
        self.use_clip = mode in ("clip", "joint")
        self.use_resp = mode in ("resp", "joint")
        d = (128 if self.use_clip else 0) + (64 if self.use_resp else 0)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, c, r):
        hs = []
        if self.use_clip:
            hs.append(self.clip(c))
        if self.use_resp:
            hs.append(self.resp(r))
        h = torch.cat(hs, 1)
        return self.head(h).squeeze(1)


def train_model(
    xc, xr, y, xvc, xvr, yv, mode, ccn, seed, epochs=22,
    shuffle_response=False,
):
    torch.manual_seed(seed)
    if shuffle_response:
        perm = np.random.RandomState(seed + 991).permutation(xr.shape[1])
        xr, xvr = xr[:, perm], xvr[:, perm]
    model = MLP(xc.shape[1], xr.shape[1], mode)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    xt_c, xt_r = torch.tensor(xc, dtype=torch.float32), torch.tensor(xr, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    xv_c, xv_r = torch.tensor(xvc, dtype=torch.float32), torch.tensor(xvr, dtype=torch.float32)
    yv_t = torch.tensor(yv, dtype=torch.float32)
    best = (-1.0, None)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt_c))
        for st in range(0, len(perm), 128):
            idx = perm[st:st + 128]
            c, r = xt_c[idx], xt_r[idx]
            logits = model(c, r)
            loss = lossf(logits, yt[idx])
            if ccn:
                # Two independent probe-dropout views.
                mask1 = (torch.rand_like(r) > 0.2).float()
                mask2 = (torch.rand_like(r) > 0.2).float()
                # Normalize masks to preserve response scale.
                mask1 /= mask1.mean(1, keepdim=True).clamp_min(0.25)
                mask2 /= mask2.mean(1, keepdim=True).clamp_min(0.25)
                z1, z2 = model(c, r * mask1), model(c, r * mask2)
                loss = loss + 0.5 * ((z1 - z2) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(xv_c, xv_r)).numpy()
        auc = roc_auc_score(yv, p)
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model


def predict(model, c, r, ccn, seed):
    with torch.no_grad():
        c, r = torch.tensor(c, dtype=torch.float32), torch.tensor(r, dtype=torch.float32)
        p = torch.sigmoid(model(c, r)).numpy()
        if ccn:
            ps = [p]
            for j in range(4):
                rng = np.random.RandomState(seed * 17 + j)
                mask = (rng.rand(*r.shape) > 0.2).astype(np.float32)
                mask /= np.maximum(mask.mean(1, keepdims=True), 0.25)
                q = torch.sigmoid(model(c, torch.tensor(r.numpy() * mask, dtype=torch.float32)))
                ps.append(q.numpy())
            p = np.mean(ps, axis=0)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "counterfactual_consistency.json"))
    args = ap.parse_args()
    rdir = os.path.join(HERE, "results")
    resp = np.load(os.path.join(rdir, "response_canon_3shard_800.npz"))
    clip = np.load(os.path.join(ROOT, "ai-image-detection", "experiments", "features_3shard.npz"))
    runs = {}
    for shard in range(3):
        print("shard", shard, flush=True)
        data = {}
        for source in ("real", "biggan", "adm", "glide"):
            data[source] = (
                clip_block(clip, source, shard),
                response_block(resp, source, shard),
            )
        runs[shard] = {}
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed)
            ri, gi = rng.permutation(LIMIT), rng.permutation(LIMIT)
            rtr, rva, rte = (
                ri[:400], ri[400:520], ri[520:]
            )
            gtr, gva, gte = (
                gi[:400], gi[400:520], gi[520:]
            )
            c_scaler = StandardScaler().fit(np.r_[data["real"][0][rtr], data["biggan"][0][gtr]])
            r_scaler = StandardScaler().fit(np.r_[data["real"][1][rtr], data["biggan"][1][gtr]])
            def view(source, idx):
                return (
                    c_scaler.transform(data[source][0][idx]),
                    r_scaler.transform(data[source][1][idx]),
                )
            rc, rr = view("real", rtr)
            gc, gr = view("biggan", gtr)
            xc, xr = np.r_[rc, gc], np.r_[rr, gr]
            y = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
            vc, vr = view("real", rva)
            gvc, gvr = view("biggan", gva)
            xvc, xvr = np.r_[vc, gvc], np.r_[vr, gvr]
            yv = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
            for name, joint, ccn in (
                ("clip_mlp", False, False),
                ("response_mlp", True, False),
                ("joint_mlp", True, False),
                ("joint_tta", True, False),
                ("ccn", True, True),
                ("ccn_shuffled", True, True),
            ):
                if name == "clip_mlp":
                    m = train_model(xc, np.zeros_like(xr), y, xvc, np.zeros_like(xvr), yv,
                                    "clip", False, seed)
                elif name == "response_mlp":
                    m = train_model(np.zeros_like(xc), xr, y, np.zeros_like(xvc), xvr, yv,
                                    "resp", False, seed)
                else:
                    m = train_model(
                        xc, xr, y, xvc, xvr, yv, "joint", ccn, seed,
                        shuffle_response=(name == "ccn_shuffled"),
                    )
                for target, idx in (
                    ("biggan", gte), ("adm", np.arange(LIMIT)), ("glide", np.arange(LIMIT)),
                ):
                    tc, tr = view(target, idx)
                    tc = np.r_[view("real", rte)[0], tc]
                    tr = np.r_[view("real", rte)[1], tr]
                    yy = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                    if name == "clip_mlp":
                        p = predict(m, tc, np.zeros_like(tr), False, seed)
                    elif name == "response_mlp":
                        p = predict(m, np.zeros_like(tc), tr, False, seed)
                    elif name == "joint_tta":
                        p = predict(m, tc, tr, True, seed)
                    else:
                        p = predict(m, tc, tr, ccn, seed)
                    runs[shard].setdefault(name, {}).setdefault(target, []).append(
                        float(roc_auc_score(yy, p))
                    )
    summary = {}
    print(f"{'target':8s} {'model':14s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in ("clip_mlp", "response_mlp", "joint_mlp", "joint_tta",
                     "ccn", "ccn_shuffled"):
            vals = [float(np.mean(runs[s][name][target])) for s in range(3)]
            summary[target][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "values": vals,
            }
            print(f"{target:8s} {name:14s} {summary[target][name]['mean']:8.4f} "
                  f"{summary[target][name]['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in vals)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
