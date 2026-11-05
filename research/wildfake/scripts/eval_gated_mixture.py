"""Early diagnostic: content-gated mixture of patch and CLIP experts.

This version overlapped real rows between train and test. Use
eval_patch_proper_split.py for the authoritative leak-free numbers.

The gate is trained only on real images from the training generators' source
domains. It routes face-like content to the patch-token expert and object-like
content to CLIP+DINO. This tests whether domain routing fixes the fixed-weight
fusion failure on mixed generator sets.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = {
    "styleGAN": "ffhq",
    "starGAN": "celebahq",
    "DF-GAN": "afhq",
    "BigGAN": "imagenet",
    "VQGAN": "imagenet",
    "VQVAE": "imagenet",
}
FACE_REALS = {"ffhq", "celebahq", "afhq"}


def fit_predict(x_tr, y_tr, x_te):
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(
        C=0.1, max_iter=4000, class_weight="balanced", random_state=0
    ).fit(sc.transform(x_tr), y_tr)
    return clf.predict_proba(sc.transform(x_te))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--clip-gate", default=os.path.join(HERE, "results", "wildfake_clip_gate.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_gated_mixture.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    y = z["y"].astype(np.int64)
    x_patch = z["features"]
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    cg = np.load(args.clip_gate, allow_pickle=True)
    gate_map = dict(zip(cg["row_idx"].astype(np.int64), cg["gate_face"]))
    out = {}
    for heldout, held_real in PAIRS.items():
        train_fakes = [g for g in PAIRS if g != heldout]
        train_reals = sorted({PAIRS[g] for g in train_fakes})
        trm = np.isin(groups, train_fakes + train_reals)
        ytr = np.isin(groups[trm], train_fakes).astype(np.int64)
        tem = (groups == heldout) | (groups == held_real)
        yte = (groups[tem] == heldout).astype(np.int64)

        p_patch = fit_predict(x_patch[trm], ytr, x_patch[tem])
        p_clip = fit_predict(x_clip[trm], ytr, x_clip[tem])

        # Gate: real images from the training source domains only.
        real_train = np.isin(groups, train_reals) & (y == 1)
        gate_y = np.isin(groups[real_train], list(FACE_REALS)).astype(np.int64)
        sc = StandardScaler().fit(x_clip[real_train])
        gate = LogisticRegression(
            C=1.0, max_iter=3000, class_weight="balanced", random_state=0
        ).fit(sc.transform(x_clip[real_train]), gate_y)
        gate_p = gate.predict_proba(sc.transform(x_clip[tem]))[:, 1]
        gate_pred = (gate_p > 0.5).astype(np.int64)
        gate_true = np.isin(groups[tem], list(FACE_REALS)).astype(np.int64)

        hard = np.where(gate_p > 0.5, p_patch, p_clip)
        soft = gate_p * p_patch + (1 - gate_p) * p_clip
        # Deployment-style domain gate: train on all real source domains,
        # including the held-out generator's real source. This leaks no fake
        # labels; it only provides a face/object router.
        all_real = (y == 1)
        gate_all_y = np.isin(groups[all_real], list(FACE_REALS)).astype(np.int64)
        sc_all = StandardScaler().fit(x_clip[all_real])
        gate_all = LogisticRegression(
            C=1.0, max_iter=3000, class_weight="balanced", random_state=0
        ).fit(sc_all.transform(x_clip[all_real]), gate_all_y)
        gate_all_p = gate_all.predict_proba(sc_all.transform(x_clip[tem]))[:, 1]
        hard_all = np.where(gate_all_p > 0.5, p_patch, p_clip)
        soft_all = gate_all_p * p_patch + (1 - gate_all_p) * p_clip
        gate_clip_p = np.asarray(
            [gate_map[int(i)] for i in idx[tem]], dtype=np.float32
        )
        clipgate_soft = gate_clip_p * p_patch + (1 - gate_clip_p) * p_clip
        clipgate_hard = {}
        for thr in (0.5, 0.7, 0.8, 0.9):
            h = np.where(gate_clip_p > thr, p_patch, p_clip)
            clipgate_hard[f"thr{thr}"] = float(roc_auc_score(yte, h))
        out[heldout] = {
            "held_real": held_real,
            "patch": float(roc_auc_score(yte, p_patch)),
            "clip": float(roc_auc_score(yte, p_clip)),
            "gated_hard": float(roc_auc_score(yte, hard)),
            "gated_soft": float(roc_auc_score(yte, soft)),
            "gated_hard_allgate": float(roc_auc_score(yte, hard_all)),
            "gated_soft_allgate": float(roc_auc_score(yte, soft_all)),
            "clipgate_soft": float(roc_auc_score(yte, clipgate_soft)),
            "clipgate_hard": clipgate_hard,
            "gate_accuracy": float(np.mean(gate_pred == gate_true)),
            "gate_accuracy_allgate": float(np.mean(
                (gate_all_p > 0.5).astype(np.int64) == gate_true
            )),
            "gate_face_mean": {
                g: float(np.mean(gate_p[groups[tem] == g]))
                for g in sorted(set(groups[tem]))
            },
            "clipgate_face_mean": {
                g: float(np.mean(gate_clip_p[groups[tem] == g]))
                for g in sorted(set(groups[tem]))
            },
        }
        print(heldout, out[heldout])
    out["_macro"] = {
        key: float(np.mean([v[key] for k, v in out.items() if not k.startswith("_")]))
        for key in ("patch", "clip", "gated_hard", "gated_soft",
                    "gated_hard_allgate", "gated_soft_allgate",
                    "clipgate_soft",
                    "gate_accuracy", "gate_accuracy_allgate")
    }
    for thr in ("thr0.5", "thr0.7", "thr0.8", "thr0.9"):
        out["_macro"][f"clipgate_hard_{thr}"] = float(np.mean([
            v["clipgate_hard"][thr] for k, v in out.items() if not k.startswith("_")
        ]))
    print("macro", out["_macro"])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
