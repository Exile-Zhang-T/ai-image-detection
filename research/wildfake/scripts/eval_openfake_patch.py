"""OpenFake modern-generator check for DINO patch statistics."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_openfake import family
from eval_wildfake import fit, predict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "openfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "results", "openfake_features_kaggle.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_patch_eval.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    ytr = z["train_y"]
    yte = z["test_y"]
    assert np.array_equal(c["train_y"][:1250], ytr)
    assert np.array_equal(c["test_y"], yte)
    assert np.array_equal(c["train_model"][:1250], z["train_model"])
    assert np.array_equal(c["test_model"], z["test_model"])
    x_clip_tr = np.c_[c["train_l10"][:1250], c["train_dino"][:1250]]
    x_clip_te = np.c_[c["test_l10"], c["test_dino"]]
    seen = {family(m) for m in z["train_model"]}
    fake_models = sorted(set(z["test_model"][yte == 1]))
    seen_models = [m for m in fake_models if family(m) in seen]
    unseen_models = [m for m in fake_models if family(m) not in seen]
    real = yte == 0
    result = {}
    sets = [
        ("patch", z["train_features"], z["test_features"]),
        ("clip", x_clip_tr, x_clip_te),
        ("patch+clip", np.c_[x_clip_tr, z["train_features"]],
         np.c_[x_clip_te, z["test_features"]]),
    ]
    if "train_mean" in z.files:
        sets.insert(1, ("mean", z["train_mean"], z["test_mean"]))
    for name, xtr, xte in sets:
        vals = []
        pers = {}
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(ytr))
            tr, va = idx[: int(.8 * len(idx))], idx[int(.8 * len(idx)):]
            sc, clf = fit(xtr[tr], ytr[tr], xtr[va], ytr[va], seed)
            p = predict(sc, clf, xte)
            vals.append(float(roc_auc_score(yte, p)))
            for m in fake_models:
                mask = ((z["test_model"] == m) & ~real) | real
                pers.setdefault(m, []).append(float(roc_auc_score(yte[mask], p[mask])))
        result[name] = {
            "pooled_mean": float(np.mean(vals)),
            "pooled_std": float(np.std(vals)),
            "seen_mean": float(np.mean([
                np.mean(pers[m]) for m in seen_models
            ])),
            "unseen_mean": float(np.mean([
                np.mean(pers[m]) for m in unseen_models if m in pers
            ])),
            "per_model": {m: float(np.mean(v)) for m, v in pers.items()},
        }
        print(name, result[name]["pooled_mean"], result[name]["seen_mean"],
              result[name]["unseen_mean"])
    with open(args.out, "w") as fh:
        json.dump({"seen_models": seen_models, "unseen_models": unseen_models,
                   "results": result}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
