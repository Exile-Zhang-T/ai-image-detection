"""Lightweight integrity checks for the retained experiment artifacts."""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path: str):
    return np.load(os.path.join(HERE, path), allow_pickle=True)


def main() -> None:
    checks = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    c = load("kaggle_outputs/wildfake_features.npz")
    z = load("kaggle_outputs/wildfake_patch_features_corrected.npz")
    canon = load("kaggle_outputs/wildfake_dino_canon_mean.npz")
    s = load("results/stylegan3_features.npz")
    check("WildFake CLIP rows", len(c["y"]) == 30000)
    check("WildFake patch rows", z["features"].shape == (30000, 29),
          str(z["features"].shape))
    check("WildFake mean rows", z["mean_tokens"].shape == (30000, 384),
          str(z["mean_tokens"].shape))
    check("WildFake index", np.array_equal(z["index"], np.arange(30000)))
    check("WildFake finite", np.isfinite(z["features"]).all()
          and np.isfinite(z["mean_tokens"]).all())
    check("canonical mean rows",
          canon["mean_tokens"].shape == (30000, 384),
          str(canon["mean_tokens"].shape))
    check("canonical alignment", np.array_equal(canon["index"], z["index"]))
    check("StyleGAN3 rows", len(s["y"]) == 20000)
    check("StyleGAN3 balance",
          np.bincount(s["y"]).tolist() == [10000, 10000],
          str(np.bincount(s["y"]).tolist()))
    if os.path.exists(os.path.join(HERE, "kaggle_outputs", "wildfake_dino_lowtoken.npz")):
        low = load("kaggle_outputs/wildfake_dino_lowtoken.npz")
        check("low-token rows", low["low32_mean"].shape == (30000, 384),
              str(low["low32_mean"].shape))
        check("low-token alignment", np.array_equal(low["index"], z["index"]))

    for rel in (
        "results/wildfake_patch_full_multiseed_corrected.json",
        "results/wildfake_full_matched_controls_corrected.json",
        "results/wildfake_native_vs_canon_mean.json",
        "results/wildfake_canon_matched_controls.json",
        "results/low_token_pilot.json",
        "results/low_token_ranking_control.json",
        "results/lowtoken_to_genimage.json",
        "results/wildfake_to_stylegan3.json",
    ):
        path = os.path.join(HERE, rel)
        check(rel, os.path.exists(path) and os.path.getsize(path) > 0)
        if os.path.exists(path):
            with open(path) as fh:
                json.load(fh)

    failed = [x for x in checks if not x[1]]
    for name, ok, detail in checks:
        print("PASS" if ok else "FAIL", name, detail)
    if failed:
        raise SystemExit(f"{len(failed)} artifact checks failed")
    print(f"all {len(checks)} artifact checks passed")


if __name__ == "__main__":
    main()
