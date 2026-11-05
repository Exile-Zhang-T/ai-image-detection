"""Evaluate patch-token statistics on the cached GenImage shards."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = "/Users/zhangjintong/HKUST/ai-image-detection/experiments/features_3shard.npz"


def clip_block(c, source, shard):
    size = 4000 if source == "biggan" else 3000
    sl = slice(shard * size, shard * size + 800)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def make_x(p, c, source, shard):
    return p[f"{source}_{shard}"], clip_block(c, source, shard)


def fit_eval(x_tr, y_tr, x_va, y_va, x_te, y_te, seed, name):
    sc, clf = fit(x_tr, y_tr, x_va, y_va, seed)
    p = predict(sc, clf, x_te)
    return float(roc_auc_score(y_te, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "genimage_patch_features.npz"))
    ap.add_argument("--clip", default=PARENT)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "genimage_patch_eval.json"))
    args = ap.parse_args()
    p = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    out = {"same_shard": {}, "pooled": {}, "cross_shard": {}}
    for shard in range(3):
        rng = np.random.RandomState(shard)
        idx = rng.permutation(800)
        tr, va, te = idx[:500], idx[500:650], idx[650:]
        pp, cc = make_x(p, c, "real", shard)
        pb, cb = make_x(p, c, "biggan", shard)
        pa, ca = make_x(p, c, "adm", shard)
        pg, cg = make_x(p, c, "glide", shard)
        for name, xr, xb, xa, xg in (
            ("patch", pp, pb, pa, pg),
            ("clip", cc, cb, ca, cg),
            ("fusion", np.c_[cc, pp], np.c_[cb, pb], np.c_[ca, pa], np.c_[cg, pg]),
        ):
            xtr = np.r_[xr[tr], xb[tr]]
            xva = np.r_[xr[va], xb[va]]
            ytr = np.r_[np.zeros(500), np.ones(500)]
            yva = np.r_[np.zeros(150), np.ones(150)]
            xte_a = np.r_[xr[te], xa]
            xte_g = np.r_[xr[te], xg]
            yte_a = np.r_[np.zeros(len(te)), np.ones(len(xa))]
            yte_g = np.r_[np.zeros(len(te)), np.ones(len(xg))]
            out["same_shard"].setdefault(name, {})[str(shard)] = {
                "adm": fit_eval(xtr, ytr, xva, yva, xte_a, yte_a, 0, name),
                "glide": fit_eval(xtr, ytr, xva, yva, xte_g, yte_g, 0, name),
            }

    # Pooled random re-shard: mix all shards before splitting.
    real = np.concatenate([p[f"real_{s}"] for s in range(3)])
    big = np.concatenate([p[f"biggan_{s}"] for s in range(3)])
    adm = np.concatenate([p[f"adm_{s}"] for s in range(3)])
    glide = np.concatenate([p[f"glide_{s}"] for s in range(3)])
    creal = np.concatenate([clip_block(c, "real", s) for s in range(3)])
    cbig = np.concatenate([clip_block(c, "biggan", s) for s in range(3)])
    cadm = np.concatenate([clip_block(c, "adm", s) for s in range(3)])
    cglide = np.concatenate([clip_block(c, "glide", s) for s in range(3)])
    for name, xr, xb, xa, xg in (
        ("patch", real, big, adm, glide),
        ("clip", creal, cbig, cadm, cglide),
        ("fusion", np.c_[creal, real], np.c_[cbig, big], np.c_[cadm, adm], np.c_[cglide, glide]),
    ):
        rng = np.random.RandomState(0)
        ri, bi = rng.permutation(len(xr)), rng.permutation(len(xb))
        rtr, rva, rte = ri[:1200], ri[1200:1500], ri[1500:]
        btr, bva = bi[:1200], bi[1200:1500]
        xtr, xva = np.r_[xr[rtr], xb[btr]], np.r_[xr[rva], xb[bva]]
        ytr = np.r_[np.zeros(1200), np.ones(1200)]
        yva = np.r_[np.zeros(300), np.ones(300)]
        xte_a = np.r_[xr[rte], xa]
        xte_g = np.r_[xr[rte], xg]
        yte_a = np.r_[np.zeros(len(rte)), np.ones(len(xa))]
        yte_g = np.r_[np.zeros(len(rte)), np.ones(len(xg))]
        out["pooled"][name] = {
            "adm": fit_eval(xtr, ytr, xva, yva, xte_a, yte_a, 0, name),
            "glide": fit_eval(xtr, ytr, xva, yva, xte_g, yte_g, 0, name),
        }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
