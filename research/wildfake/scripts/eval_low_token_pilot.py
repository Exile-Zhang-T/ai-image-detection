"""Pilot: low-norm DINO token means, local LOGO and StyleGAN3 transfer."""

from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def low_tokens(tokens: np.ndarray, k: int) -> np.ndarray:
    t = tokens.astype(np.float32)
    norms = np.linalg.norm(t, axis=2)
    order = np.argsort(norms, axis=1)
    return np.take_along_axis(t, order[:, :k, None], axis=1).mean(1)


def main() -> None:
    z = np.load(
        os.path.join(HERE, "results", "wildfake_patch_tokens.npz"),
        allow_pickle=True,
    )
    f = np.load(
        os.path.join(HERE, "results", "wildfake_patch_features.npz"),
        allow_pickle=True,
    )
    c = np.load(
        os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
        allow_pickle=True,
    )
    s = np.load(
        os.path.join(HERE, "results", "stylegan3_features.npz"),
        allow_pickle=True,
    )
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    y_real = (z["y"] == 1).astype(np.int64)
    idx = f["row_idx"].astype(np.int64)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    spaces = {
        "low8": low_tokens(z["tokens"], 8),
        "low16": low_tokens(z["tokens"], 16),
        "low32": low_tokens(z["tokens"], 32),
        "mean": f["mean_tokens"].astype(np.float32),
        "clip": x_clip,
    }
    fake_names = sorted(set(groups[y_real == 0]))
    out = {"local_logo": {}, "external": {}, "source_control": {}}
    for name, x in spaces.items():
        per = {}
        for heldout in fake_names:
            vals = []
            for seed in range(5):
                tr, va, te = stratified_split(groups, conditions, seed)
                trm = (y_real[tr] == 1) | (groups[tr] != heldout)
                vam = (y_real[va] == 1) | (groups[va] != heldout)
                tem = (y_real[te] == 1) | (groups[te] == heldout)
                sc, clf = fit(x[tr][trm], y_real[tr][trm],
                              x[va][vam], y_real[va][vam], seed)
                vals.append(float(roc_auc_score(
                    y_real[te][tem], predict(sc, clf, x[te][tem])
                )))
            per[heldout] = float(np.mean(vals))
        out["local_logo"][name] = per
    # External transfer: train on all local training rows, test StyleGAN3.
    for name, x in spaces.items():
        # Use the corresponding StyleGAN3 feature block.
        if name == "mean":
            xte = s["mean_tokens"].astype(np.float32)
        elif name.startswith("low"):
            xte = s[name + "_mean"].astype(np.float32)
        else:
            xte = np.c_[s["l10"], s["dino"]].astype(np.float32)
        vals = []
        for seed in range(5):
            tr, va, _ = stratified_split(groups, conditions, seed)
            sc, clf = fit(x[tr], y_real[tr], x[va], y_real[va], seed)
            vals.append(float(roc_auc_score(
                s["y"].astype(np.int64), predict(sc, clf, xte)
            )))
        out["external"][name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "values": vals,
        }
    # Real-only source controls on StyleGAN3 for the two face sources.
    for name, x in spaces.items():
        rows = {}
        for source in ("ffhq", "celebahq"):
            vals = []
            for seed in range(5):
                tr, va, _ = stratified_split(groups, conditions, seed)
                trm = (y_real[tr] == 1)
                vam = (y_real[va] == 1)
                ytr = (groups[tr][trm] == source).astype(np.int64)
                yva = (groups[va][vam] == source).astype(np.int64)
                sc, clf = fit(x[tr][trm], ytr, x[va][vam], yva, seed)
                xte = (
                    s[name + "_mean"].astype(np.float32)
                    if name.startswith("low")
                    else s["mean_tokens"].astype(np.float32)
                    if name == "mean"
                    else np.c_[s["l10"], s["dino"]].astype(np.float32)
                )
                vals.append(float(roc_auc_score(
                    (s["y"] == 1).astype(np.int64), predict(sc, clf, xte)
                )))
            rows[source] = {"mean": float(np.mean(vals)),
                            "std": float(np.std(vals)), "values": vals}
        out["source_control"][name] = rows
    path = os.path.join(HERE, "results", "low_token_pilot.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    for section in ("external",):
        print(section, {
            k: round(v["mean"], 3) for k, v in out[section].items()
        })
    print("local macro", {
        k: round(float(np.mean(list(v.values()))), 3)
        for k, v in out["local_logo"].items()
    })
    print("source control", {
        k: {source: round(v["mean"], 3) for source, v in rows.items()}
        for k, rows in out["source_control"].items()
    })
    print("wrote", path)


if __name__ == "__main__":
    main()
