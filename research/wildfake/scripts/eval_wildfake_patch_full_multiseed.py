"""Repeated, source-conditioned LOGO evaluation for the full WildFake cache."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
OTHER = {"VQGAN", "VQVAE", "MAGE", "MAE"}


def macro(per: dict[str, float]) -> dict:
    gan = [v for k, v in per.items() if k in GAN]
    other = [v for k, v in per.items() if k in OTHER]
    diff = [v for k, v in per.items() if k not in GAN and k not in OTHER]
    return {
        "macro": float(np.mean(list(per.values()))),
        "gan": float(np.mean(gan)),
        "diffusion": float(np.mean(diff)),
        "other": float(np.mean(other)),
        "min": min(per.items(), key=lambda kv: kv[1]),
    }


def nearest_real_source(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train: np.ndarray,
) -> dict[str, str]:
    """Choose a content-matched real source using training rows and CLIP only."""
    real_names = sorted(set(groups[train][y[train] == 1]))
    fake_names = sorted(set(groups[train][y[train] == 0]))
    scaler = StandardScaler().fit(x[train])
    real_centroids = {
        name: scaler.transform(x[(y == 1) & (groups == name) & np.isin(
            np.arange(len(y)), train
        )]).mean(0)
        for name in real_names
    }
    mapping = {}
    for name in fake_names:
        mask = (y == 0) & (groups == name) & np.isin(np.arange(len(y)), train)
        fake_centroid = scaler.transform(x[mask]).mean(0)
        mapping[name] = min(
            real_names,
            key=lambda source: float(
                np.linalg.norm(fake_centroid - real_centroids[source])
            ),
        )
    return mapping


def fit_rf(x, y, xt):
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=0,
        n_jobs=-1,
    ).fit(x, y)
    return clf.predict_proba(xt)[:, 1]


def summarize(rows: dict, names: tuple[str, ...]) -> dict:
    out = {}
    for key, values in rows.items():
        per_seed = values
        out[key] = {
            "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed)),
            "values": [float(v) for v in per_seed],
        }
    out["_macro"] = macro({k: v["mean"] for k, v in out.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features.npz"),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rf-every-seed", action="store_true")
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_patch_full_multiseed.json"),
    )
    args = ap.parse_args()

    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    if not (idx.min() == 0 and idx.max() == len(c["y"]) - 1):
        raise ValueError("patch index is not the full CLIP range")
    for key in ("group", "condition", "y"):
        if not np.array_equal(c[key][idx], z[key]):
            raise ValueError(f"patch and CLIP {key} do not align")

    y = (z["y"] == 1).astype(np.int64)  # 0=fake, 1=real
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"].astype(np.float32)
    x_mean = z["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    fake_names = sorted(set(groups[y == 0]))
    real_names = sorted(set(groups[y == 1]))

    tr0, _, _ = stratified_split(groups, conditions, 0)
    source_map = nearest_real_source(x_clip, y, groups, tr0)
    print("nearest real source:", json.dumps(source_map, indent=2), flush=True)

    methods = ("patch", "dino_mean", "clip", "mean_clip_0.25",
               "mean_clip_0.5", "mean_clip_0.75")
    runs = {
        "all_real": {m: {g: [] for g in fake_names} for m in methods},
        "matched_real": {m: {g: [] for g in fake_names} for m in methods},
    }
    if args.rf_every_seed:
        runs["all_real"]["patch_rf"] = {g: [] for g in fake_names}
        runs["matched_real"]["patch_rf"] = {g: [] for g in fake_names}

    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        print(f"seed {seed}: train={len(tr)} val={len(va)} test={len(te)}", flush=True)
        for heldout in fake_names:
            tr_mask = (y[tr] == 1) | (groups[tr] != heldout)
            va_mask = (y[va] == 1) | (groups[va] != heldout)
            te_mask = (y[te] == 1) | (groups[te] == heldout)
            tr_idx, va_idx, te_idx = tr[tr_mask], va[va_mask], te[te_mask]
            ytr, yva, yte = y[tr_idx], y[va_idx], y[te_idx]

            sc, clf = fit(x_patch[tr_idx], ytr, x_patch[va_idx], yva, seed)
            p_patch = predict(sc, clf, x_patch[te_idx])
            sc, clf = fit(x_mean[tr_idx], ytr, x_mean[va_idx], yva, seed)
            p_mean = predict(sc, clf, x_mean[te_idx])
            sc, clf = fit(x_clip[tr_idx], ytr, x_clip[va_idx], yva, seed)
            p_clip = predict(sc, clf, x_clip[te_idx])
            preds = {
                "patch": p_patch,
                "dino_mean": p_mean,
                "clip": p_clip,
                "mean_clip_0.25": 0.25 * p_mean + 0.75 * p_clip,
                "mean_clip_0.5": 0.5 * p_mean + 0.5 * p_clip,
                "mean_clip_0.75": 0.75 * p_mean + 0.25 * p_clip,
            }
            if args.rf_every_seed:
                preds["patch_rf"] = fit_rf(
                    x_patch[tr_idx], ytr, x_patch[te_idx]
                )

            matched = source_map[heldout]
            masks = {
                "all_real": np.ones(len(te_idx), dtype=bool),
                "matched_real": (
                    (groups[te_idx] == heldout) | (groups[te_idx] == matched)
                ),
            }
            for protocol, mask in masks.items():
                for method, pred in preds.items():
                    yb = yte[mask]
                    pb = pred[mask]
                    if len(set(yb)) < 2:
                        raise ValueError(f"{protocol}/{method}/{heldout} lacks classes")
                    runs[protocol][method][heldout].append(
                        float(roc_auc_score(yb, pb))
                    )
            print(
                f"  {heldout:28s} all={runs['all_real']['clip'][heldout][-1]:.3f}"
                f" matched={runs['matched_real']['clip'][heldout][-1]:.3f}"
                f" source={matched}",
                flush=True,
            )

    result = {
        "protocol": {
            "n": int(len(y)),
            "fake": int((y == 0).sum()),
            "real": int((y == 1).sum()),
            "seeds": args.seeds,
            "fake_generators": fake_names,
            "real_sources": real_names,
            "nearest_real_source": source_map,
            "rf_every_seed": args.rf_every_seed,
        },
        "all_real": {},
        "matched_real": {},
    }
    for protocol in ("all_real", "matched_real"):
        for method in runs[protocol]:
            result[protocol][method] = {
                g: {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "values": [float(x) for x in v],
                }
                for g, v in runs[protocol][method].items()
            }
            result[protocol][method]["_macro"] = macro({
                g: result[protocol][method][g]["mean"]
                for g in fake_names
            })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    for protocol in ("all_real", "matched_real"):
        print("\n", protocol)
        for method in result[protocol]:
            print(method, result[protocol][method]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
