"""Mixture-of-real-process-laws pilot on canonical response descriptors."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_GRID = (1, 4, 8, 16)


def unpack(z, source, shard, limit=300):
    x = z[source + "_resp"][shard * limit:(shard + 1) * limit]
    static = x[:, :9]
    conds = np.stack(
        [static + x[:, 9 + 9 * j:9 + 9 * (j + 1)] for j in range(12)],
        axis=1,
    )
    return static, conds


def fit_operator(clean, cond, idx, alpha=10.0):
    if len(idx) < 8:
        return Ridge(alpha=alpha).fit(clean[0], cond[0, 0])
    return Ridge(alpha=alpha).fit(clean[idx], cond[idx, 0])


def fit_family(clean, conds, idx, alpha=10.0):
    return [
        Ridge(alpha=alpha).fit(clean[idx], conds[idx, j])
        for j in range(12)
    ]


def residuals(clean, conds, ops):
    return np.stack(
        [
            np.linalg.norm(op.predict(clean) - conds[:, j], axis=1)
            for j, op in enumerate(ops)
        ],
        axis=1,
    )


def fit_probe(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    a, b = sc.transform(x), sc.transform(xv)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=5000, class_weight="balanced", random_state=seed
        ).fit(a, y)
        auc = roc_auc_score(yv, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def run_shard(z, shard, seeds, k):
    r, rc = unpack(z, "real", shard)
    g, gc = unpack(z, "biggan", shard)
    a, ac = unpack(z, "adm", shard)
    l, lc = unpack(z, "glide", shard)
    out = {t: {"mixture": [], "global": [], "response": []}
           for t in ("biggan", "adm", "glide")}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(300), rng.permutation(300)
        rtr, rva, rte = (
            ri[:150], ri[150:195], ri[195:]
        )
        gtr, gva, gte = (
            gi[:150], gi[150:195], gi[195:]
        )
        rs = StandardScaler().fit(r[rtr])
        R, G, A, L = map(rs.transform, (r, g, a, l))
        # Real-only response fingerprints; cluster IDs are never fitted on
        # fake rows.
        fingerprint = (rc - r[:, None, :]).reshape(len(r), -1)
        fs = StandardScaler().fit(fingerprint[rtr])
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(
            fs.transform(fingerprint[rtr])
        )
        labels = np.full(len(r), -1, dtype=int)
        labels[rtr] = km.labels_
        # Fallback family fitted on all real training rows.
        global_ops = fit_family(R, rc, rtr)
        cluster_ops = []
        for c in range(k):
            idx = rtr[labels[rtr] == c]
            if len(idx) < 8:
                cluster_ops.append(global_ops)
            else:
                cluster_ops.append(fit_family(R, rc, idx))
        # For each image, use the minimum residual over real laws.
        def mix_res(X, C):
            all_res = [residuals(X, C, ops) for ops in cluster_ops]
            return np.min(np.stack(all_res, axis=0), axis=0)
        Rr = mix_res(R, rc)
        Rg = mix_res(G, gc)
        Ra = mix_res(A, ac)
        Rl = mix_res(L, lc)
        Gr = residuals(R, rc, global_ops)
        Gg = residuals(G, gc, global_ops)
        Ga = residuals(A, ac, global_ops)
        Gl = residuals(L, lc, global_ops)
        # Normalize residual features using real training rows only.
        def norm_res(X, train):
            return (X - train.mean(0)) / (train.std(0) + 1e-8)
        Rr, Rg, Ra, Rl = [
            norm_res(x, Rr[rtr]) for x in (Rr, Rg, Ra, Rl)
        ]
        Gr, Gg, Ga, Gl = [
            norm_res(x, Gr[rtr]) for x in (Gr, Gg, Ga, Gl)
        ]
        # Response-delta baseline.
        D = lambda x: (x - r[rtr].mean(0)[None, None, :]).reshape(len(x), -1)
        # Use per-source deltas relative to its own clean descriptor.
        def resp_delta(static, conds):
            return (conds - static[:, None, :]).reshape(len(static), -1)
        Dr, Dg, Da, Dl = [
            resp_delta(x, y) for x, y in ((r, rc), (g, gc), (a, ac), (l, lc))
        ]
        dsc = StandardScaler().fit(Dr[rtr])
        Dr, Dg, Da, Dl = [dsc.transform(x) for x in (Dr, Dg, Da, Dl)]
        for name, vals in (("mixture", (Rr, Rg, Ra, Rl)),
                           ("global", (Gr, Gg, Ga, Gl)),
                           ("response", (Dr, Dg, Da, Dl))):
            Xr, Xg, Xa, Xl = vals
            sc, clf = fit_probe(
                np.r_[Xr[rtr], Xg[gtr]],
                np.r_[np.zeros(len(rtr)), np.ones(len(gtr))],
                np.r_[Xr[rva], Xg[gva]],
                np.r_[np.zeros(len(rva)), np.ones(len(gva))],
                seed,
            )
            for target, x, idx in (
                ("biggan", Xr[rte], gte),
                ("adm", Xa, np.arange(300)),
                ("glide", Xl, np.arange(300)),
            ):
                fake = {"biggan": Xg, "adm": Xa, "glide": Xl}[target]
                xt = np.r_[Xr[rte], fake[idx]]
                yt = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                out[target][name].append(
                    float(roc_auc_score(yt, clf.predict_proba(sc.transform(xt))[:, 1]))
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "mixture_lawbook.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    runs = {}
    for k in K_GRID:
        print("K", k, flush=True)
        runs[str(k)] = {s: run_shard(z, s, args.seeds, k) for s in range(3)}
    summary = {}
    print(f"{'K':3s} {'target':8s} {'mixture':>8s} {'global':>8s} {'response':>8s}  shards(mixture)")
    for k in K_GRID:
        summary[str(k)] = {}
        for target in ("biggan", "adm", "glide"):
            summary[str(k)][target] = {}
            for name in ("mixture", "global", "response"):
                vals = [float(np.mean(runs[str(k)][s][target][name])) for s in range(3)]
                summary[str(k)][target][name] = {
                    "mean": float(np.mean(vals)),
                    "values": vals,
                }
            m = summary[str(k)][target]["mixture"]
            print(f"{k:3d} {target:8s} {m['mean']:8.4f} "
                  f"{summary[str(k)][target]['global']['mean']:8.4f} "
                  f"{summary[str(k)][target]['response']['mean']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in m['values'])}]")
    with open(args.out, "w") as f:
        json.dump({"k_grid": K_GRID, "runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
