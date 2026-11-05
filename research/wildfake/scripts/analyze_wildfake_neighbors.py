"""Diagnose which real source each fake generator resembles in CLIP/DINO space."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, normalize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_neighbors.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    groups = z["group"].astype(str)
    real = z["y"] == 1
    fake = ~real
    real_groups = sorted(set(groups[real]))
    fake_groups = sorted(set(groups[fake]))
    out = {"real_sources": real_groups, "generators": {}}
    for space, raw in (("clip", z["l10"]), ("dino", z["dino"]), ("concat", np.c_[z["l10"], z["dino"]])):
        x = normalize(StandardScaler().fit_transform(raw))
        centroids = {g: x[real & (groups == g)].mean(0) for g in real_groups}
        centroids = {g: c / (np.linalg.norm(c) + 1e-12) for g, c in centroids.items()}
        for g in fake_groups:
            sims = {r: float(np.mean(x[fake & (groups == g)] @ c)) for r, c in centroids.items()}
            top = max(sims, key=sims.get)
            out["generators"].setdefault(g, {})[space] = {
                "top_real_source": top,
                "top_similarity": sims[top],
                "all_similarities": sims,
            }

    # Can a real-source classifier assign each fake generator to its nearest source?
    x = normalize(StandardScaler().fit_transform(np.c_[z["l10"], z["dino"]]))
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    acc = float(cross_val_score(clf, x[real], groups[real], cv=cv, scoring="accuracy").mean())
    clf.fit(x[real], groups[real])
    out["real_source_cv_accuracy"] = acc
    for g in fake_groups:
        prob = clf.predict_proba(x[fake & (groups == g)])
        pred = clf.classes_[prob.mean(0).argmax()]
        out["generators"][g]["source_classifier"] = {
            "predicted_source": str(pred),
            "mean_probabilities": {
                str(c): float(p) for c, p in zip(clf.classes_, prob.mean(0))
            },
        }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("real-source CV accuracy", round(acc, 4))
    for g in fake_groups:
        print(f"{g:28s} clip->{out['generators'][g]['clip']['top_real_source']:12s} "
              f"dino->{out['generators'][g]['dino']['top_real_source']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
