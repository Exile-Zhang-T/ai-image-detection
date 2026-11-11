"""End-to-end pixel ResNet18 control."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))
from aidetect.data import iter_parquet  # noqa: E402

DATA = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}


def canonicalize(image):
    im = image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def make_cache(limit: int, out: str):
    arrays = {}
    for source, (folder, fname, label) in DATA.items():
        path = os.path.join(ROOT, "ai-image-detection", "data", "raw", folder, fname)
        rows = [canonicalize(s.image) for s in iter_parquet(
            path, source=source, label=label, limit=limit
        )]
        arrays[source + "_x"] = np.asarray(rows)
        print("loaded", source, len(rows), flush=True)
    np.savez_compressed(out, **arrays)
    print("wrote", out)


def make_model(device):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 1)
    for p in model.fc.parameters():
        p.requires_grad = True
    return model.to(device)


def train_one(xr, xg, xa, xl, seed, device):
    rng = np.random.RandomState(seed)
    ri = rng.permutation(len(xr))
    gi = rng.permutation(len(xg))
    rtr, rva, rte = ri[:len(rx := xr) // 2], ri[len(rx) // 2:int(len(rx) * .65)], ri[int(len(rx) * .65):]
    gtr, gva, gte = gi[:len(xg) // 2], gi[len(xg) // 2:int(len(xg) * .65)], gi[int(len(xg) * .65):]
    train_x = np.r_[xr[rtr], xg[gtr]]
    train_y = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
    val_x = np.r_[xr[rva], xg[gva]]
    val_y = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    xtr = tensor(train_x)
    xva = tensor(val_x)
    ytr = torch.tensor(train_y, dtype=torch.float32)
    yva = torch.tensor(val_y, dtype=torch.float32)
    train_ds = TensorDataset(xtr, ytr)
    model = make_model(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    best = (-1.0, None)
    for epoch in range(8):
        model.train()
        for xb, yb in DataLoader(train_ds, batch_size=32, shuffle=True):
            xb = ((xb - mean) / std).to(device)
            yb = yb.to(device)
            logits = model(xb).squeeze(1)
            loss = lossf(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(((xva - mean) / std).to(device))).cpu().numpy()
        auc = roc_auc_score(val_y, pv)
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    model.eval()
    out = {}
    for target, x, idx in (("biggan", xg, gte), ("adm", xa, np.arange(len(xa))),
                           ("glide", xl, np.arange(len(xl)))):
        xt = tensor(np.r_[xr[rte], x[idx]])
        with torch.no_grad():
            p = torch.sigmoid(model(((xt - mean) / std).to(device))).cpu().numpy()
        y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
        out[target] = float(roc_auc_score(y, p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "raw_pixels_300.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "deep_cnn.json"))
    args = ap.parse_args()
    if not os.path.exists(args.cache):
        make_cache(args.limit, args.cache)
    z = np.load(args.cache)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    runs = []
    for seed in range(args.seeds):
        print("seed", seed, flush=True)
        runs.append(train_one(z["real_x"], z["biggan_x"], z["adm_x"], z["glide_x"],
                              seed, device))
    summary = {}
    for target in ("biggan", "adm", "glide"):
        vals = [r[target] for r in runs]
        summary[target] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                           "values": vals}
        print(target, summary[target])
    json.dump({"runs": runs, "summary": summary}, open(args.out, "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
