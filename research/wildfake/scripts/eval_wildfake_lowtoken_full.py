"""Full WildFake evaluation of low-norm DINO token means."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_patch_full_multiseed import macro, nearest_real_source

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lowtoken",
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_dino_lowtoken.npz"
        ),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_lowtoken_full.json"),
    )
    args = ap.parse_args()
    z = np.load(args.lowtoken, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    y_real = (z["y"] == 1).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    spaces = {
        "low8": z["low8_mean"].astype(np.float32),
        "low16": z["low16_mean"].astype(np.float32),
        "low32": z["low32_mean"].astype(np.float32),
        "mean": z["mean_tokens"].astype(np.float32),
        "clip": x_clip,
    }
    fake_names = sorted(set(groups[y_real == 0]))
    tr0, _, _ = stratified_split(groups, conditions, 0)
    source_map = nearest_real_source(x_clip, y_real, groups, tr0)
    protocols = ("all_real", "matched_real", "matched_train")
    runs = {
        p: {name: {g: [] for g in fake_names} for name in spaces}
        for p in protocols
    }
    source_runs = {name: {g: [] for g in fake_names} for name in spaces}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            trm = (y_real[tr] == 1) | (groups[tr] != heldout)
            vam = (y_real[va] == 1) | (groups[va] != heldout)
            tem = (y_real[te] == 1) | (groups[te] == heldout)
            tr_idx, va_idx, te_idx = tr[trm], va[vam], te[tem]
            matched = source_map[heldout]
            matched_mask = (
                (groups[te_idx] == heldout) | (groups[te_idx] == matched)
            )
            model_tr_mask = (y_real[tr] == 1) | (groups[tr] != heldout)
            # matched_train additionally removes all non-matched real rows.
            train_matched = np.zeros(len(tr), dtype=bool)
            train_matched |= (groups[tr] == matched) | (groups[tr] != heldout)
            train_matched &= (y_real[tr] == 1) | (groups[tr] != heldout)
            train_matched &= ((y_real[tr] == 1) & (groups[tr] == matched)) | (
                y_real[tr] == 0
            )
            val_matched = np.zeros(len(va), dtype=bool)
            val_matched |= (groups[va] == matched) | (groups[va] != heldout)
            val_matched &= ((y_real[va] == 1) & (groups[va] == matched)) | (
                y_real[va] == 0
            )
            test_matched = (groups[te_idx] == heldout) | (
                groups[te_idx] == matched
            )
            preds = {}
            for name, x in spaces.items():
                sc, clf = fit(
                    x[tr][trm], y_real[tr][trm],
                    x[va][vam], y_real[va][vam], seed,
                )
                preds[name] = predict(sc, clf, x[te_idx])
                # Same-source training: all non-heldout fakes + matched real.
                sc, clf = fit(
                    x[tr][train_matched], y_real[tr][train_matched],
                    x[va][val_matched], y_real[va][val_matched], seed,
                )
                p_m = predict(sc, clf, x[te_idx])
                runs["matched_train"][name][heldout].append(
                    float(roc_auc_score(y_real[te_idx][test_matched],
                                        p_m[test_matched]))
                )
            for protocol, mask in (
                ("all_real", np.ones(len(te_idx), dtype=bool)),
                ("matched_real", matched_mask),
            ):
                for name, p in preds.items():
                    runs[protocol][name][heldout].append(
                        float(roc_auc_score(y_real[te_idx][mask], p[mask]))
                    )
            # Real-only source control, same test rows.
            source_tr = (y_real[tr] == 1)
            source_va = (y_real[va] == 1)
            ys_tr = (groups[tr][source_tr] == matched).astype(np.int64)
            ys_va = (groups[va][source_va] == matched).astype(np.int64)
            for name, x in spaces.items():
                sc, clf = fit(
                    x[tr][source_tr], ys_tr,
                    x[va][source_va], ys_va, seed,
                )
                p = predict(sc, clf, x[te_idx])
                source_runs[name][heldout].append(
                    float(roc_auc_score(y_real[te_idx][matched_mask],
                                        p[matched_mask]))
                )
        print("seed", seed, flush=True)
    out = {"protocol": {
        "seeds": args.seeds,
        "n": int(len(y_real)),
        "fake_generators": fake_names,
        "source_map": source_map,
    }, "results": {}, "source_control": {}}
    for protocol in protocols:
        out["results"][protocol] = {}
        for name in spaces:
            out["results"][protocol][name] = {
                g: {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "values": [float(x) for x in v],
                }
                for g, v in runs[protocol][name].items()
            }
            out["results"][protocol][name]["_macro"] = macro({
                g: out["results"][protocol][name][g]["mean"]
                for g in fake_names
            })
    for name in spaces:
        out["source_control"][name] = {
            g: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "values": [float(x) for x in v],
            }
            for g, v in source_runs[name].items()
        }
        out["source_control"][name]["_macro"] = macro({
            g: out["source_control"][name][g]["mean"] for g in fake_names
        })
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for protocol in protocols:
        print("\n", protocol)
        for name in spaces:
            print(name, out["results"][protocol][name]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
