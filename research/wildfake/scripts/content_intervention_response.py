"""Content-conditioned residual test at the larger 800/shard response sample."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
LIMIT = 800
K = 10


def content_block(c, source, shard, limit):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + limit)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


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


def run(blocks, clip, shard, seeds):
    sl = slice(shard * LIMIT, (shard + 1) * LIMIT)
    C = {s: content_block(clip, s, shard, LIMIT) for s in ("real", "biggan", "adm", "glide")}
    P = {s: blocks[s + "_resp"][sl] for s in C}
    out = {t: {name: [] for name in ("clip", "process", "residual", "clip_residual",
                                     "content_distance", "shuffle_residual")}
           for t in ("biggan", "adm", "glide")}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(LIMIT), rng.permutation(LIMIT)
        rtr, rva, rte = (
            ri[:LIMIT // 2], ri[LIMIT // 2:int(LIMIT * 0.65)],
            ri[int(LIMIT * 0.65):],
        )
        gtr, gva, gte = (
            gi[:LIMIT // 2], gi[LIMIT // 2:int(LIMIT * 0.65)],
            gi[int(LIMIT * 0.65):],
        )
        cs = StandardScaler().fit(C["real"][rtr])
        ps = StandardScaler().fit(P["real"][rtr])
        Cx = {s: cs.transform(C[s]) for s in C}
        Px = {s: ps.transform(P[s]) for s in P}
        nn = NearestNeighbors(n_neighbors=K + 1, n_jobs=-1).fit(Cx["real"][rtr])
        pos = {int(idx): i for i, idx in enumerate(rtr)}

        def residual(source, idx, loo):
            _, nbr = nn.kneighbors(Cx[source][idx], n_neighbors=K + 1)
            if loo:
                rows = []
                for row, q in zip(nbr, idx):
                    own = pos.get(int(q), -1)
                    rows.append([x for x in row if int(x) != own][:K])
                nbr = np.asarray(rows)
            else:
                nbr = nbr[:, :K]
            return Px[source][idx] - Px["real"][rtr][nbr].mean(1)

        D = {}
        for key, source, idx, loo in (
            ("real", "real", rtr, True),
            ("real_val", "real", rva, False),
            ("real_test", "real", rte, False),
            ("biggan", "biggan", gtr, False),
            ("biggan_val", "biggan", gva, False),
            ("biggan_test", "biggan", gte, False),
            ("adm", "adm", np.arange(LIMIT), False),
            ("glide", "glide", np.arange(LIMIT), False),
        ):
            R = residual(source, idx, loo)
            D[key] = {
                "clip": Cx[source][idx],
                "process": Px[source][idx],
                "residual": R,
                "clip_residual": np.c_[Cx[source][idx], R],
                "content_distance": None,
                "shuffle_residual": None,
            }
        # content distance is computed separately from the neighbour distances.
        for key, source, idx in (
            ("real", "real", rtr), ("real_val", "real", rva),
            ("real_test", "real", rte), ("biggan", "biggan", gtr),
            ("biggan_val", "biggan", gva), ("biggan_test", "biggan", gte),
            ("adm", "adm", np.arange(LIMIT)), ("glide", "glide", np.arange(LIMIT)),
        ):
            dist, _ = nn.kneighbors(Cx[source][idx], n_neighbors=K)
            D[key]["content_distance"] = dist.mean(1)[:, None]
        # Shuffle content neighbourhoods; process marginal stays fixed.
        for key, source, idx in (
            ("real", "real", rtr), ("real_val", "real", rva),
            ("real_test", "real", rte), ("biggan", "biggan", gtr),
            ("biggan_val", "biggan", gva), ("biggan_test", "biggan", gte),
            ("adm", "adm", np.arange(LIMIT)), ("glide", "glide", np.arange(LIMIT)),
        ):
            nbr = rng.randint(0, len(rtr), size=(len(idx), K))
            D[key]["shuffle_residual"] = Px[source][idx] - Px["real"][rtr][nbr].mean(1)
        for name in out["adm"]:
            xtr = np.r_[D["real"][name], D["biggan"][name]]
            ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
            xva = np.r_[D["real_val"][name], D["biggan_val"][name]]
            yva = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
            sc, clf = fit_probe(xtr, ytr, xva, yva, seed)
            for target, key in (("biggan", "biggan_test"), ("adm", "adm"), ("glide", "glide")):
                xte = np.r_[D["real_test"][name], D[key][name]]
                yte = np.r_[np.zeros(len(rte)), np.ones(len(D[key][name]))]
                out[target][name].append(
                    float(roc_auc_score(yte, clf.predict_proba(sc.transform(xte))[:, 1]))
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "content_response_800.json"))
    args = ap.parse_args()
    r = np.load(os.path.join(HERE, "results", "response_canon_3shard_800.npz"))
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments", "features_3shard.npz"))
    runs = {s: run(r, c, s, args.seeds) for s in range(3)}
    summary = {}
    print(f"{'target':8s} {'features':18s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in runs[0][target]:
            vals = [float(np.mean(runs[s][target][name])) for s in runs]
            summary[target][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "shards": [
                    {"mean": vals[s], "values": runs[s][target][name]}
                    for s in runs
                ],
            }
            print(f"{target:8s} {name:18s} {summary[target][name]['mean']:8.4f} "
                  f"{summary[target][name]['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in vals)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
