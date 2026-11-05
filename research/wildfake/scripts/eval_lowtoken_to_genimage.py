"""WildFake-trained low-token probes on the small GenImage sample."""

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
    s = np.load(
        os.path.join(HERE, "results", "genimage_lowtoken_sample.npz"),
        allow_pickle=True,
    )
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    y = (z["y"] == 1).astype(np.int64)
    t = z["tokens"].astype(np.float32)
    order = np.argsort(np.linalg.norm(t, axis=2), axis=1)
    spaces = {
        "low32": np.take_along_axis(
            t, order[:, :32, None], axis=1
        ).mean(1),
        "mean": f["mean_tokens"].astype(np.float32),
    }
    out = {"rows": int(len(s["real_low32"])), "results": {}}
    for name, x in spaces.items():
        rows = []
        for seed in range(5):
            tr, va, _ = stratified_split(groups, conditions, seed)
            sc, clf = fit(x[tr], y[tr], x[va], y[va], seed)
            real = s["real_low32"] if name == "low32" else s["real_mean"]
            for fake_name in ("ADM", "GLIDE"):
                fake = s[f"{fake_name}_low32"] if name == "low32" else s[f"{fake_name}_mean"]
                p = predict(sc, clf, np.r_[fake, real])
                yt = np.r_[np.zeros(len(fake)), np.ones(len(real))]
                rows.append({
                    "seed": seed,
                    "fake": fake_name,
                    "auroc": float(roc_auc_score(yt, p)),
                })
        out["results"][name] = {
            "per_fake": {
                fake: {
                    "auroc_mean": float(np.mean([
                        r["auroc"] for r in rows if r["fake"] == fake
                    ])),
                    "auroc_std": float(np.std([
                        r["auroc"] for r in rows if r["fake"] == fake
                    ])),
                }
                for fake in ("ADM", "GLIDE")
            },
            "pooled_mean": float(np.mean([r["auroc"] for r in rows])),
        }
    path = os.path.join(HERE, "results", "lowtoken_to_genimage.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
