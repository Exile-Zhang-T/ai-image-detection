"""Transfer the WildFake-trained probes to OpenFakeTiny's disjoint test split."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_openfake import family, normalized_labels
from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--wildfake",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument(
        "--wildfake-patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features.npz"),
    )
    ap.add_argument(
        "--openfake",
        default=os.path.join(HERE, "results", "openfake_features_kaggle.npz"),
    )
    ap.add_argument(
        "--openfake-patch",
        default=os.path.join(HERE, "results", "openfake_patch_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_to_openfake.json"),
    )
    args = ap.parse_args()

    w = np.load(args.wildfake, allow_pickle=True)
    wp = np.load(args.wildfake_patch, allow_pickle=True)
    idx = wp["index"].astype(np.int64)
    g = w["group"].astype(str)
    c = w["condition"].astype(str)
    y_real = (w["y"] == 1).astype(np.int64)
    x_clip = np.c_[w["l10"], w["dino"]].astype(np.float32)
    x_mean = wp["mean_tokens"].astype(np.float32)
    x_patch_all = wp["features"].astype(np.float32)
    x_patch_clean = np.delete(x_patch_all, [20, 21], axis=1)
    for key in ("group", "condition", "y"):
        if not np.array_equal(w[key][idx], wp[key]):
            raise ValueError(f"WildFake {key} alignment failed")

    o = np.load(args.openfake, allow_pickle=True)
    op = np.load(args.openfake_patch, allow_pickle=True)
    _, y_of_test, flipped = normalized_labels(o)
    y_of_real = (y_of_test == 0).astype(np.int64)
    x_clip_of = np.c_[o["test_l10"], o["test_dino"]].astype(np.float32)
    x_mean_of = op["test_mean"].astype(np.float32)
    x_patch_of = op["test_features"].astype(np.float32)
    x_patch_of_clean = np.delete(x_patch_of, [20, 21], axis=1)
    models = o["test_model"].astype(str)
    real = y_of_real == 1
    fake_models = sorted(set(models[~real]))
    fake_families = {m: family(m) for m in fake_models}

    feature_sets = {
        "patch_all": (x_patch_all, x_patch_of),
        "patch_clean": (x_patch_clean, x_patch_of_clean),
        "dino_mean": (x_mean, x_mean_of),
        "clip": (x_clip, x_clip_of),
        "clip_mean_concat": (
            np.c_[x_clip, x_mean],
            np.c_[x_clip_of, x_mean_of],
        ),
    }
    out = {
        "protocol": {
            "train": "WildFake 30k, all generators; no OpenFake rows used for fitting",
            "test": "OpenFakeTiny core test, 16 modern generators",
            "openfake_labels_flipped": flipped,
            "seeds": args.seeds,
            "n_wildfake": int(len(y_real)),
            "n_openfake": int(len(y_of_real)),
            "openfake_fake_models": fake_models,
            "openfake_fake_families": fake_families,
        },
        "results": {},
    }

    preds = {}
    for seed in range(args.seeds):
        tr, va, _ = stratified_split(g, c, seed)
        for name, (xtr_all, xte) in feature_sets.items():
            sc, clf = fit(xtr_all[tr], y_real[tr], xtr_all[va], y_real[va], seed)
            p = predict(sc, clf, xte)
            preds.setdefault(name, []).append(p)
            per_model = {}
            for m in fake_models:
                mask = (models == m) | real
                per_model[m] = float(roc_auc_score(y_of_real[mask], p[mask]))
            per_family = {}
            for fam in sorted(set(fake_families.values())):
                mm = np.isin(models, [m for m in fake_models if fake_families[m] == fam])
                mask = mm | real
                per_family[fam] = float(roc_auc_score(y_of_real[mask], p[mask]))
            out["results"].setdefault(name, []).append({
                "seed": seed,
                "pooled": float(roc_auc_score(y_of_real, p)),
                "per_model": per_model,
                "per_family": per_family,
            })
            print(f"{name} seed {seed}: pooled={out['results'][name][-1]['pooled']:.4f}",
                  flush=True)

        # Late fusion of independently fitted mean and CLIP probes.
        sc, clf = fit(x_mean[tr], y_real[tr], x_mean[va], y_real[va], seed)
        p_mean = predict(sc, clf, x_mean_of)
        sc, clf = fit(x_clip[tr], y_real[tr], x_clip[va], y_real[va], seed)
        p_clip = predict(sc, clf, x_clip_of)
        x_reddit = np.c_[o["reddit_l10"], o["reddit_dino"]].astype(np.float32)
        y_reddit_real = (o["reddit_y"].astype(np.int64) == 0).astype(np.int64)
        p_reddit = predict(sc, clf, x_reddit)
        p_fuse = 0.5 * p_mean + 0.5 * p_clip
        preds.setdefault("mean_clip_0.5", []).append(p_fuse)
        per_model = {
            m: float(roc_auc_score(
                y_of_real[(models == m) | real],
                p_fuse[(models == m) | real],
            ))
            for m in fake_models
        }
        per_family = {}
        for fam in sorted(set(fake_families.values())):
            mm = np.isin(models, [m for m in fake_models if fake_families[m] == fam])
            mask = mm | real
            per_family[fam] = float(roc_auc_score(y_of_real[mask], p_fuse[mask]))
        out["results"].setdefault("mean_clip_0.5", []).append({
            "seed": seed,
            "pooled": float(roc_auc_score(y_of_real, p_fuse)),
            "per_model": per_model,
            "per_family": per_family,
        })
        out.setdefault("reddit_clip", []).append({
            "seed": seed,
            "auroc": float(roc_auc_score(y_reddit_real, p_reddit)),
            "n_real": int((y_reddit_real == 1).sum()),
            "n_fake": int((y_reddit_real == 0).sum()),
        })
        print(f"mean_clip_0.5 seed {seed}: pooled={out['results']['mean_clip_0.5'][-1]['pooled']:.4f}",
              flush=True)
        print(f"reddit clip seed {seed}: auroc={out['reddit_clip'][-1]['auroc']:.4f}",
              flush=True)

    out["summary"] = {}
    for name, rows in out["results"].items():
        out["summary"][name] = {
            "pooled_mean": float(np.mean([r["pooled"] for r in rows])),
            "pooled_std": float(np.std([r["pooled"] for r in rows])),
            "per_model_mean": {
                m: float(np.mean([r["per_model"][m] for r in rows]))
                for m in fake_models
            },
            "per_family_mean": {
                fam: float(np.mean([r["per_family"][fam] for r in rows]))
                for fam in sorted(set(fake_families.values()))
            },
        }
    out["summary"]["reddit_clip"] = {
        "auroc_mean": float(np.mean([r["auroc"] for r in out["reddit_clip"]])),
        "auroc_std": float(np.std([r["auroc"] for r in out["reddit_clip"]])),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nsummary")
    for name, row in out["summary"].items():
        if "pooled_mean" in row:
            print(name, row["pooled_mean"], row["pooled_std"])
        else:
            print(name, row)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
