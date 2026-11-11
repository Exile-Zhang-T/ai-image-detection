"""WildFake-trained CLIP/DINO probes on the parent GenImage caches."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "ai-image-detection", "experiments"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--wildfake",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument(
        "--wildfake-patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"),
    )
    ap.add_argument(
        "--genimage-l10",
        default=os.path.join(PARENT, "features_3shard.npz"),
    )
    ap.add_argument(
        "--genimage-dino",
        default=os.path.join(PARENT, "features_dino_combined.npz"),
    )
    ap.add_argument(
        "--genimage-patch",
        default=os.path.join(HERE, "results", "genimage_patch_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_to_genimage_full.json"),
    )
    args = ap.parse_args()

    w = np.load(args.wildfake, allow_pickle=True)
    wp = np.load(args.wildfake_patch, allow_pickle=True)
    g = w["group"].astype(str)
    c = w["condition"].astype(str)
    y_real = (w["y"] == 1).astype(np.int64)
    x_clip_w = np.c_[w["l10"], w["dino"]].astype(np.float32)
    x_mean_w = wp["mean_tokens"].astype(np.float32)

    gl = np.load(args.genimage_l10, allow_pickle=True)
    gd = np.load(args.genimage_dino, allow_pickle=True)
    gp = np.load(args.genimage_patch, allow_pickle=True)
    n_real = len(gd["real_y"])
    if n_real % 2:
        raise ValueError("expected two 3000-row GenImage real shards")
    # The parent caches were generated on the same ordered shard rows.
    x_real_clip = np.c_[gl["real_l10"][:n_real], gd["real_dino_patch_std"]].astype(
        np.float32
    )
    x_real_mean = gd["real_dino_patch_mean"].astype(np.float32)
    x_real_patch = np.concatenate([
        np.delete(gp[f"real_{i}"], [20, 21], axis=1)
        for i in range(2)
    ]).astype(np.float32)
    test = {
        "real": (x_real_clip, x_real_mean, gd["real_y"], x_real_patch),
        "ADM": (
            np.c_[gl["adm_l10"][:n_real], gd["adm_dino_patch_std"]].astype(np.float32),
            gd["adm_dino_patch_mean"].astype(np.float32),
            gd["adm_y"],
            np.concatenate([
                np.delete(gp[f"adm_{i}"], [20, 21], axis=1)
                for i in range(2)
            ]).astype(np.float32),
        ),
        "GLIDE": (
            np.c_[gl["glide_l10"][:n_real], gd["glide_dino_patch_std"]].astype(np.float32),
            gd["glide_dino_patch_mean"].astype(np.float32),
            gd["glide_y"],
            np.concatenate([
                np.delete(gp[f"glide_{i}"], [20, 21], axis=1)
                for i in range(2)
            ]).astype(np.float32),
        ),
    }
    for name, (_, _, y, _) in test.items():
        if len(y) != n_real:
            raise ValueError(f"GenImage {name} has unexpected row count")
    print("external rows", n_real, "per key", flush=True)

    out = {
        "protocol": {
            "train": "WildFake 30k, all generators",
            "test": "parent GenImage two 3000-row real shards",
            "seeds": args.seeds,
            "genimage_rows": int(n_real),
        },
        "results": {},
    }
    for seed in range(args.seeds):
        tr, va, _ = stratified_split(g, c, seed)
        sc_mean, clf_mean = fit(x_mean_w[tr], y_real[tr], x_mean_w[va], y_real[va], seed)
        sc_clip, clf_clip = fit(x_clip_w[tr], y_real[tr], x_clip_w[va], y_real[va], seed)
        sc_concat, clf_concat = fit(
            np.c_[x_clip_w, x_mean_w][tr],
            y_real[tr],
            np.c_[x_clip_w, x_mean_w][va],
            y_real[va],
            seed,
        )
        sc_patch, clf_patch = fit(
            np.delete(wp["features"], [20, 21], axis=1)[tr],
            y_real[tr],
            np.delete(wp["features"], [20, 21], axis=1)[va],
            y_real[va],
            seed,
        )
        p_real_mean = predict(sc_mean, clf_mean, x_real_mean)
        p_real_clip = predict(sc_clip, clf_clip, x_real_clip)
        p_real_concat = predict(sc_concat, clf_concat, np.c_[x_real_clip, x_real_mean])
        p_real_patch = predict(
            sc_patch, clf_patch, test["real"][3]
        )
        for fake_name in ("ADM", "GLIDE"):
            xf_clip, xf_mean, yf, xf_patch = test[fake_name]
            p_fake_mean = predict(sc_mean, clf_mean, xf_mean)
            p_fake_clip = predict(sc_clip, clf_clip, xf_clip)
            p_fake_concat = predict(sc_concat, clf_concat, np.c_[xf_clip, xf_mean])
            p_fake_patch = predict(sc_patch, clf_patch, xf_patch)
            for method, pr, pf in (
                ("dino_mean", p_real_mean, p_fake_mean),
                ("clip", p_real_clip, p_fake_clip),
                ("clip_mean_concat", p_real_concat, p_fake_concat),
                ("patch_clean", p_real_patch, p_fake_patch),
                ("mean_clip_0.5", 0.5 * p_real_mean + 0.5 * p_real_clip,
                 0.5 * p_fake_mean + 0.5 * p_fake_clip),
            ):
                y = np.r_[np.zeros(len(pf)), np.ones(len(pr))]
                p = np.r_[pf, pr]
                key = f"{fake_name}/{method}"
                out["results"].setdefault(key, []).append({
                    "seed": seed,
                    "auroc": float(roc_auc_score(y, p)),
                    "real_mean": float(pr.mean()),
                    "fake_mean": float(pf.mean()),
                })
                print(key, seed, out["results"][key][-1], flush=True)

    out["summary"] = {
        key: {
            "auroc_mean": float(np.mean([r["auroc"] for r in rows])),
            "auroc_std": float(np.std([r["auroc"] for r in rows])),
        }
        for key, rows in out["results"].items()
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
