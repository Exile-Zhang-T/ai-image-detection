"""Test whether real-image transformation operators transfer to unseen generators.

The features are residual norms of affine operators fitted on clean real
descriptors.  A classifier is fitted on real+BigGAN only; ADM and GLIDE are
never used to fit an operator or choose its ridge strength.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDITIONS = [
    "jpeg50", "jpeg70", "jpeg90", "down50", "down75",
    "blur05", "blur10", "blur20", "noise01", "noise05",
    "gamma08", "gamma12",
]
SETS = ("static", "response", "operator", "response_operator")


def unpack(z: np.lib.npyio.NpzFile, source: str, shard: int, limit: int):
    x = z[source + "_resp"][shard * limit:(shard + 1) * limit]
    static = x[:, :9]
    conds = np.stack(
        [static + x[:, 9 + 9 * j:9 + 9 * (j + 1)] for j in range(12)],
        axis=1,
    )
    return static, conds


def fit_operator(
    clean_train: np.ndarray,
    target_train: np.ndarray,
    clean_val: np.ndarray,
    target_val: np.ndarray,
) -> Ridge:
    best = None
    for alpha in (0.1, 1.0, 10.0, 100.0):
        reg = Ridge(alpha=alpha).fit(clean_train, target_train)
        mse = float(np.mean((reg.predict(clean_val) - target_val) ** 2))
        if best is None or mse < best[0]:
            best = (mse, alpha, reg)
    return Ridge(alpha=best[1]).fit(clean_train, target_train)


def residual_features(
    clean: np.ndarray,
    conds: np.ndarray,
    operators: list[Ridge],
) -> np.ndarray:
    out = []
    for j, op in enumerate(operators):
        out.append(np.linalg.norm(op.predict(clean) - conds[:, j], axis=1))
    return np.stack(out, axis=1)


def fit_probe(x_train, y_train, x_val, y_val, seed):
    sc = StandardScaler().fit(x_train)
    a, b = sc.transform(x_train), sc.transform(x_val)
    best = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(a, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def make_all_features(
    clean: np.ndarray,
    conds: np.ndarray,
    op: list[Ridge],
    op_resid: np.ndarray,
    static_scaler: StandardScaler,
    response_scaler: StandardScaler,
    op_scaler: StandardScaler,
) -> dict[str, np.ndarray]:
    response = (conds - clean[:, None, :]).reshape(len(clean), -1)
    return {
        "static": static_scaler.transform(clean),
        "response": response_scaler.transform(response),
        "operator": op_scaler.transform(op_resid),
        "response_operator": np.c_[
            response_scaler.transform(response),
            op_scaler.transform(op_resid),
        ],
    }


def run_shard(z, shard, limit, seeds):
    r, rc = unpack(z, "real", shard, limit)
    g, gc = unpack(z, "biggan", shard, limit)
    a, ac = unpack(z, "adm", shard, limit)
    l, lc = unpack(z, "glide", shard, limit)
    targets = {"biggan": (g, gc), "adm": (a, ac), "glide": (l, lc)}
    out = {t: {name: [] for name in SETS} for t in targets}
    oneclass = {t: [] for t in targets}
    control = {"shuffle": {t: [] for t in targets},
               "random_operator": {t: [] for t in targets}}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(len(r)), rng.permutation(len(g))
        rtr, rva, rte = (
            ri[:len(r) // 2],
            ri[len(r) // 2:int(len(r) * 0.65)],
            ri[int(len(r) * 0.65):],
        )
        gtr, gva, gte = (
            gi[:len(g) // 2],
            gi[len(g) // 2:int(len(g) * 0.65)],
            gi[int(len(g) * 0.65):],
        )
        static_scaler = StandardScaler().fit(r[rtr])
        response_scaler = StandardScaler().fit(
            (rc[rtr] - r[rtr, None, :]).reshape(len(rtr), -1)
        )
        ops = [
            fit_operator(r[rtr], rc[rtr, j], r[rva], rc[rva, j])
            for j in range(12)
        ]
        rr = residual_features(r, rc, ops)
        rg = residual_features(g, gc, ops)
        ra = residual_features(a, ac, ops)
        rl = residual_features(l, lc, ops)
        op_scaler = StandardScaler().fit(rr[rtr])
        sets = {}
        for name, (static, conds, resid) in {
            "real": (r, rc, rr),
            "biggan": (g, gc, rg),
            "adm": (a, ac, ra),
            "glide": (l, lc, rl),
        }.items():
            sets[name] = make_all_features(
                static, conds, ops, resid,
                static_scaler, response_scaler, op_scaler,
            )
        for name in SETS:
            x_train = np.r_[sets["real"][name][rtr], sets["biggan"][name][gtr]]
            y_train = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
            x_val = np.r_[sets["real"][name][rva], sets["biggan"][name][gva]]
            y_val = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
            sc, clf = fit_probe(x_train, y_train, x_val, y_val, seed)
            for target, (_, _) in targets.items():
                idx = gte if target == "biggan" else np.arange(len(sets[target][name]))
                x_test = np.r_[sets["real"][name][rte], sets[target][name][idx]]
                y_test = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                out[target][name].append(
                    float(roc_auc_score(y_test, clf.predict_proba(sc.transform(x_test))[:, 1]))
                )

        # One-class residual model: real fitting data only.
        lw = LedoitWolf().fit(op_scaler.transform(rr[rtr]))
        for target, (_, _) in targets.items():
            idx = gte if target == "biggan" else np.arange(limit)
            x = np.r_[op_scaler.transform(rr[rte]), op_scaler.transform(
                {"biggan": rg, "adm": ra, "glide": rl}[target][idx]
            )]
            y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            oneclass[target].append(float(roc_auc_score(y, lw.mahalanobis(x))))

        # Condition shuffle: keep the operator but relabel its target. This
        # destroys the correspondence between clean and transformed features.
        perm = rng.permutation(12)
        shuffled_ops = [
            fit_operator(r[rtr], rc[rtr, perm[j]], r[rva], rc[rva, perm[j]])
            for j in range(12)
        ]
        shuf = {
            "real": residual_features(r, rc, shuffled_ops),
            "biggan": residual_features(g, gc, shuffled_ops),
            "adm": residual_features(a, ac, shuffled_ops),
            "glide": residual_features(l, lc, shuffled_ops),
        }
        shuf_scaler = StandardScaler().fit(shuf["real"][rtr])
        shuf_train = np.r_[shuf_scaler.transform(shuf["real"][rtr]),
                           shuf_scaler.transform(shuf["biggan"][gtr])]
        shuf_y = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        shuf_val = np.r_[shuf_scaler.transform(shuf["real"][rva]),
                         shuf_scaler.transform(shuf["biggan"][gva])]
        shuf_yv = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
        ssc, sclf = fit_probe(shuf_train, shuf_y, shuf_val, shuf_yv, seed)
        for target, (_, _) in targets.items():
            idx = gte if target == "biggan" else np.arange(limit)
            x = np.r_[shuf_scaler.transform(shuf["real"][rte]),
                      shuf_scaler.transform(shuf[target][idx])]
            y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            control["shuffle"][target].append(
                float(roc_auc_score(y, sclf.predict_proba(ssc.transform(x))[:, 1]))
            )

        # Random operator: pair each real clean row with a permuted transformed
        # row. The target marginals stay real, the operator correspondence dies.
        row_perm = rng.permutation(len(rtr))
        random_ops = [
            Ridge(alpha=10.0).fit(r[rtr], rc[rtr[row_perm], j])
            for j in range(12)
        ]
        rand = {
            "real": residual_features(r, rc, random_ops),
            "biggan": residual_features(g, gc, random_ops),
            "adm": residual_features(a, ac, random_ops),
            "glide": residual_features(l, lc, random_ops),
        }
        rand_scaler = StandardScaler().fit(rand["real"][rtr])
        rtr_x = np.r_[rand_scaler.transform(rand["real"][rtr]),
                      rand_scaler.transform(rand["biggan"][gtr])]
        rva_x = np.r_[rand_scaler.transform(rand["real"][rva]),
                      rand_scaler.transform(rand["biggan"][gva])]
        rsc, rclf = fit_probe(rtr_x, shuf_y, rva_x, shuf_yv, seed)
        for target, (_, _) in targets.items():
            idx = gte if target == "biggan" else np.arange(limit)
            x = np.r_[rand_scaler.transform(rand["real"][rte]),
                      rand_scaler.transform(rand[target][idx])]
            y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            control["random_operator"][target].append(
                float(roc_auc_score(y, rclf.predict_proba(rsc.transform(x))[:, 1]))
            )
    return out, oneclass, control


def summarize(runs):
    summary = {}
    for target in ("biggan", "adm", "glide"):
        means = [float(np.mean(runs[s][0][target][name]))
                 for s in runs for name in [SETS[2]]]
        # The primary summary uses the operator set; other sets are stored raw.
        summary[target] = {}
        for name in SETS:
            vals = [float(np.mean(runs[s][0][target][name])) for s in runs]
            summary[target][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "values": vals,
            }
        vals = [float(np.mean(runs[s][1][target])) for s in runs]
        summary[target]["oneclass"] = {
            "mean": float(np.mean(vals)),
            "range": float(np.max(vals) - np.min(vals)),
            "values": vals,
        }
        for cname in ("shuffle", "random_operator"):
            vals = [float(np.mean(runs[s][2][cname][target])) for s in runs]
            summary[target][cname] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "values": vals,
            }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "operator_algebra.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    runs = {}
    for s in range(3):
        print("evaluating shard", s, flush=True)
        runs[s] = run_shard(z, s, args.limit, args.seeds)
    summary = summarize(runs)
    print(f"{'target':8s} {'features':18s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        for name in SETS + ("oneclass", "shuffle", "random_operator"):
            r = summary[target][name]
            print(f"{target:8s} {name:18s} {r['mean']:8.4f} {r['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in r['values'])}]")
    with open(args.out, "w") as f:
        json.dump({"sets": SETS, "runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
