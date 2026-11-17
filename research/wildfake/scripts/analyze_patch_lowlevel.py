"""Low-level image-stat controls for the patch-token StyleGAN cue."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import laplace
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = ("styleGAN", "starGAN", "DF-GAN")


def stats(path):
    im = Image.open(path).convert("RGB").resize((200, 200), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    g = a[..., 0] * .299 + a[..., 1] * .587 + a[..., 2] * .114
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    gx = np.diff(g, axis=1)
    gy = np.diff(g, axis=0)
    return np.asarray([
        g.mean(), g.std(), sat.mean(), sat.std(),
        laplace(g).var(),
        np.sqrt(gx[:-1] ** 2 + gy[:, :-1] ** 2).mean(),
        (a[..., 0] - a[..., 1]).std(), (a[..., 1] - a[..., 2]).std(),
    ], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_lowlevel_control.json"))
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    low = np.stack([stats(os.path.join(args.root, x["path"])) for x in meta])
    z = np.load(args.patch, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    assert np.array_equal(np.asarray([x["row_idx"] for x in meta]), idx)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    patch = z["features"]
    out = {"correlations": {}, "three_gan": {}}
    # Correlations between token-norm mean and simple image stats.
    for j, name in enumerate(("brightness", "contrast", "sat_mean", "sat_std",
                              "lap_var", "grad_energy", "rg_std", "gb_std")):
        out["correlations"][name] = float(np.corrcoef(patch[:, 0], low[:, j])[0, 1])
    runs = {}
    for seed in range(3):
        tr, va, te = stratified_split(groups, conditions, seed)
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
            ytr = np.isin(groups[trm], train_gans).astype(np.int64)
            yva = np.isin(groups[vam], train_gans).astype(np.int64)
            yte = (groups[tem] == heldout).astype(np.int64)
            for name, x in (
                ("lowlevel", low),
                ("patch", patch),
                ("patch+lowlevel", np.c_[patch, low]),
            ):
                sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                p = predict(sc, clf, x[tem])
                runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, p))
                )
    out["three_gan"] = {
        g: {name: {"mean": float(np.mean(v)), "values": v}
            for (h, name), v in runs.items() if h == g}
        for g in GAN
    }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
