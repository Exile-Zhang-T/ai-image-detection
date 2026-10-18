"""Why does layer 10 transfer best? Per-layer shift alignment.

For each CLIP layer, compute mean-shift directions relative to real images and
their pairwise cosines. Compare with the measured transfer AUROC.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = [4, 6, 8, 10, 12]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_clip_layers_fixed.npz"))
    ap.add_argument("--results", default=os.path.join(ROOT, "experiments", "multiseed_layers.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    try:
        res = json.load(open(args.results))
    except Exception:
        res = {}

    rng = np.random.RandomState(0)
    n = {"real": len(z["real_y"]), "biggan": len(z["biggan_y"]),
         "adm": len(z["adm_y"]), "glide": len(z["glide_y"])}
    fits = {s: rng.permutation(n[s])[: n[s] // 2] for s in n}

    print(f"{'layer':>5s} {'cos(bg,adm)':>12s} {'cos(bg,glide)':>14s} "
          f"{'oracle_adm':>11s} {'oracle_glide':>13s} {'dirX_adm':>9s} "
          f"{'dirX_glide':>11s} {'AUROC_adm':>10s} {'AUROC_glide':>12s}")
    rows = []
    for L in LAYERS:
        key = f"l{L}"
        mean_real = z["real_" + key][fits["real"]].mean(0)
        deltas = {}
        for g in ["biggan", "adm", "glide"]:
            deltas[g] = z[g + "_" + key][fits[g]].mean(0) - mean_real
        cb_a = float(unit(deltas["biggan"]) @ unit(deltas["adm"]))
        cb_g = float(unit(deltas["biggan"]) @ unit(deltas["glide"]))
        ca_g = float(unit(deltas["adm"]) @ unit(deltas["glide"]))
        oracle, fisher = {}, {}
        real_test = z["real_" + key][np.setdiff1d(np.arange(n["real"]), fits["real"])]
        for g in ["adm", "glide"]:
            idx = np.setdiff1d(np.arange(n[g]), fits[g])
            Xg = z[g + "_" + key][idx]
            sr = real_test @ deltas[g]
            sg = Xg @ deltas[g]
            y = np.r_[np.zeros(len(sr)), np.ones(len(sg))]
            oracle[g] = roc_auc_score(y, np.r_[sr, sg])
            fisher[g] = (sg.mean() - sr.mean()) ** 2 / (sr.var() + sg.var() + 1e-12)
        # zero-training transfer of the BigGAN direction
        d_bg = unit(deltas["biggan"])
        dirx = {}
        for g in ["adm", "glide"]:
            idx = np.setdiff1d(np.arange(n[g]), fits[g])
            sr = real_test @ d_bg
            sg = z[g + "_" + key][idx] @ d_bg
            y = np.r_[np.zeros(len(sr)), np.ones(len(sg))]
            dirx[g] = roc_auc_score(y, np.r_[sr, sg])
        a_adm = res.get(key, {}).get("adm", [float("nan")])
        a_gli = res.get(key, {}).get("glide", [float("nan")])
        a_adm = float(np.mean(a_adm)) if a_adm else float("nan")
        a_gli = float(np.mean(a_gli)) if a_gli else float("nan")
        print(f"{L:5d} {cb_a:12.3f} {cb_g:14.3f} {oracle['adm']:11.3f} "
              f"{oracle['glide']:13.3f} {dirx['adm']:9.3f} {dirx['glide']:11.3f} "
              f"{a_adm:10.3f} {a_gli:12.3f}")
        rows.append({"layer": L, "cos_bg_adm": cb_a, "cos_bg_glide": cb_g,
                     "cos_adm_glide": ca_g, "oracle_adm": float(oracle["adm"]),
                     "oracle_glide": float(oracle["glide"]),
                     "dir_transfer_adm": float(dirx["adm"]),
                     "dir_transfer_glide": float(dirx["glide"]),
                     "fisher_adm": float(fisher["adm"]), "fisher_glide": float(fisher["glide"]),
                     "auc_adm": a_adm, "auc_glide": a_gli})

    out = os.path.join(ROOT, "experiments", "layer_alignment.json")
    json.dump(rows, open(out, "w"), indent=2)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
