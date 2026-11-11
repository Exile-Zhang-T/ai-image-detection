"""High-vs-low token-norm selection control on the local token subset."""

from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    z = np.load(
        os.path.join(HERE, "results", "wildfake_patch_tokens.npz"),
        allow_pickle=True,
    )
    f = np.load(
        os.path.join(HERE, "results", "wildfake_patch_features.npz"),
        allow_pickle=True,
    )
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    y = (z["y"] == 1).astype(np.int64)
    t = z["tokens"].astype(np.float32)
    order = np.argsort(np.linalg.norm(t, axis=2), axis=1)
    spaces = {"mean": f["mean_tokens"].astype(np.float32)}
    for k in (8, 16, 32, 64):
        spaces[f"low{k}"] = np.take_along_axis(
            t, order[:, :k, None], axis=1
        ).mean(1)
        spaces[f"high{k}"] = np.take_along_axis(
            t, order[:, -k:, None], axis=1
        ).mean(1)
    out = {}
    for name, x in spaces.items():
        vals = []
        for seed in range(5):
            tr, va, te = stratified_split(groups, conditions, seed)
            per = []
            for heldout in sorted(set(groups[y == 0])):
                trm = (y[tr] == 1) | (groups[tr] != heldout)
                vam = (y[va] == 1) | (groups[va] != heldout)
                tem = (y[te] == 1) | (groups[te] == heldout)
                sc, clf = fit(
                    x[tr][trm], y[tr][trm],
                    x[va][vam], y[va][vam], seed,
                )
                per.append(float(roc_auc_score(
                    y[te][tem], predict(sc, clf, x[te][tem])
                )))
            vals.append(float(np.mean(per)))
        out[name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "values": vals,
        }
    path = os.path.join(HERE, "results", "low_token_ranking_control.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
