"""Why is ADM hard to transfer to, when it is easy to separate with an oracle?

Decompose each target generator's mean-shift direction into
  - a component along the BigGAN direction (what a BigGAN-trained detector can see)
  - an orthogonal residual (generator-specific evidence)
and evaluate the discriminative power of each component on the target.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def auc_dir(real, fake, d):
    d = unit(d)
    s = np.r_[real @ d, fake @ d]
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    return roc_auc_score(y, s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--key", default="l10")
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "shift_decomposition.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    k = args.key
    rng = np.random.RandomState(0)
    n = {s: len(z[s + "_" + k]) for s in ["real", "biggan", "adm", "glide"]}
    fit = {s: rng.permutation(n[s])[: n[s] // 2] for s in n}
    test = {s: np.setdiff1d(np.arange(n[s]), fit[s]) for s in n}

    mean_real = z["real_" + k][fit["real"]].mean(0)
    deltas = {g: z[g + "_" + k][fit[g]].mean(0) - mean_real for g in ["biggan", "adm", "glide"]}
    u_bg = unit(deltas["biggan"])

    print(f"feature={k}")
    print(f"{'target':8s} {'cos(bg)':>8s} {'orth_frac':>10s} {'AUC_shared':>11s} "
          f"{'AUC_resid':>10s} {'AUC_oracle':>11s}")
    rows = []
    for g in ["biggan", "adm", "glide"]:
        d = deltas[g]
        a = float(d @ u_bg)
        r = d - a * u_bg
        orth = float(np.linalg.norm(r) ** 2 / (np.linalg.norm(d) ** 2 + 1e-12))
        real_t = z["real_" + k][test["real"]]
        fake_t = z[g + "_" + k][test[g]]
        auc_shared = auc_dir(real_t, fake_t, u_bg)
        auc_resid = auc_dir(real_t, fake_t, r) if np.linalg.norm(r) > 1e-8 else float("nan")
        auc_oracle = auc_dir(real_t, fake_t, d)
        cos = float(unit(d) @ u_bg)
        print(f"{g:8s} {cos:8.3f} {orth:10.3f} {auc_shared:11.3f} "
              f"{auc_resid:10.3f} {auc_oracle:11.3f}")
        rows.append({"target": g, "cos_bg": cos, "orthogonal_fraction": orth,
                     "auc_shared": float(auc_shared), "auc_residual": float(auc_resid),
                     "auc_oracle": float(auc_oracle)})

    json.dump(rows, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
