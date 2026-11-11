"""Content-conditioned process residuals and their controls."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from eval_combination import clip_block, low_block  # noqa: E402

LIMIT = 300
K = 10
SETS = ("clip", "process", "residual", "clip_residual", "content_distance",
        "shuffle_residual")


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


def run_shard(blocks, clip, shard, seeds):
    data = {}
    for source in ("real", "biggan", "adm", "glide"):
        data[source] = (
            clip_block(clip, source, shard),
            low_block(blocks, source, shard),
        )
    out = {t: {name: [] for name in SETS} for t in ("biggan", "adm", "glide")}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri = rng.permutation(LIMIT)
        gi = rng.permutation(LIMIT)
        rtr, rva, rte = (
            ri[:LIMIT // 2],
            ri[LIMIT // 2:int(LIMIT * 0.65)],
            ri[int(LIMIT * 0.65):],
        )
        gtr, gva, gte = (
            gi[:LIMIT // 2],
            gi[LIMIT // 2:int(LIMIT * 0.65)],
            gi[int(LIMIT * 0.65):],
        )
        # Content and process scalers are fitted on real training rows.
        c_scaler = StandardScaler().fit(data["real"][0][rtr])
        p_scaler = StandardScaler().fit(data["real"][1][rtr])
        content = {s: c_scaler.transform(data[s][0]) for s in data}
        process = {s: p_scaler.transform(data[s][1]) for s in data}
        nn = NearestNeighbors(n_neighbors=K + 1, n_jobs=-1).fit(
            content["real"][rtr]
        )
        pos = {int(idx): i for i, idx in enumerate(rtr)}

        def residual(source, idx, leave_one_out=False):
            dist, nbr = nn.kneighbors(content[source][idx], n_neighbors=K + 1)
            take = nbr
            if leave_one_out:
                # Remove the query itself from each neighbourhood.
                filtered = []
                for row, query in zip(nbr, idx):
                    own = pos.get(int(query), -1)
                    filtered.append([x for x in row if int(x) != own][:K])
                take = np.asarray(filtered)
            else:
                take = nbr[:, :K]
            local_mean = process["real"][rtr][take].mean(1)
            return process[source][idx] - local_mean, dist[:, :K].mean(1)

        def build(source, idx, loo):
            res, dist = residual(source, idx, loo)
            return {
                "clip": content[source][idx],
                "process": process[source][idx],
                "residual": res,
                "clip_residual": np.c_[content[source][idx], res],
                "content_distance": dist[:, None],
                "shuffle_residual": None,
            }

        # Raw and content-conditioned features for every split.
        splits = {}
        for source, (idx, loo) in {
            "real": (rtr, True),
            "real_val": (rva, False),
            "real_test": (rte, False),
            "biggan": (gtr, False),
            "biggan_val": (gva, False),
            "biggan_test": (gte, False),
            "adm": (np.arange(LIMIT), False),
            "glide": (np.arange(LIMIT), False),
        }.items():
            our_source = source.replace("_test", "").replace("_val", "")
            splits[source] = build(our_source, idx, loo)

        # Content-shuffle control: use random real neighbours rather than
        # content neighbours. This keeps the marginal process distribution.
        def shuffled_residual(source, idx):
            base_source = source.replace("_val", "").replace("_test", "")
            random_nbr = rng.randint(0, len(rtr), size=(len(idx), K))
            local_mean = process["real"][rtr][random_nbr].mean(1)
            return process[base_source][idx] - local_mean

        splits["real"]["shuffle_residual"] = shuffled_residual("real", rtr)
        splits["real_val"]["shuffle_residual"] = shuffled_residual("real", rva)
        splits["real_test"]["shuffle_residual"] = shuffled_residual("real", rte)
        for s, idx in (("biggan", gtr), ("biggan_val", gva),
                       ("biggan_test", gte), ("adm", np.arange(LIMIT)),
                       ("glide", np.arange(LIMIT))):
            splits[s]["shuffle_residual"] = shuffled_residual(s, idx)

        for name in SETS:
            x_train = np.r_[splits["real"][name], splits["biggan"][name]]
            y_train = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
            x_val = np.r_[splits["real_val"][name], splits["biggan_val"][name]]
            y_val = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
            sc, clf = fit_probe(x_train, y_train, x_val, y_val, seed)
            for target, test_key in (("biggan", "biggan_test"),
                                     ("adm", "adm"), ("glide", "glide")):
                x_test = np.r_[
                    splits["real_test"][name],
                    splits[test_key][name],
                ]
                y_test = np.r_[
                    np.zeros(len(rte)),
                    np.ones(len(splits[test_key][name])),
                ]
                out[target][name].append(
                    float(roc_auc_score(
                        y_test,
                        clf.predict_proba(sc.transform(x_test))[:, 1],
                    ))
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "content_intervention.json"))
    args = ap.parse_args()
    R = os.path.join(HERE, "results")
    pg = np.load(os.path.join(R, "pg_3shard_800.npz"))
    dep = np.load(os.path.join(R, "depth_canon_3shard_300.npz"))
    ph = np.load(os.path.join(R, "phase_3shard_300.npz"))
    rs = np.load(os.path.join(R, "response_canon_3shard_300.npz"))
    co = np.load(os.path.join(R, "color_3shard_300.npz"))
    sem = np.load(os.path.join(R, "semantic_3shard_300.npz"))
    clip = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                                "features_3shard.npz"))
    blocks = (pg, dep, ph, rs, co, sem)
    runs = {s: run_shard(blocks, clip, s, args.seeds) for s in range(3)}
    summary = {}
    print(f"{'target':8s} {'features':18s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in SETS:
            vals = [float(np.mean(runs[s][target][name])) for s in runs]
            summary[target][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "shards": [
                    {"mean": vals[s], "std": float(np.std(runs[s][target][name])),
                     "values": runs[s][target][name]}
                    for s in runs
                ],
            }
            print(f"{target:8s} {name:18s} {summary[target][name]['mean']:8.4f} "
                  f"{summary[target][name]['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in vals)}]")
    with open(args.out, "w") as f:
        json.dump({"sets": SETS, "runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
