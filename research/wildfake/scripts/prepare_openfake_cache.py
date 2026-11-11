"""Convert the Kaggle OpenFake feature cache to the repository convention.

The Kaggle extractor encoded real as 1. This script flips labels to y=1=fake,
merges core train+validation for final fitting, and keeps the Reddit split as
an out-of-domain real-world stress test.
"""

from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    z = np.load(args.kaggle, allow_pickle=True)
    out = {}
    groups = {
        "train": ["core_train", "core_validation"],
        "test": ["core_test"],
        "reddit": ["reddit_test"],
    }
    for split, parts in groups.items():
        for field in ("l10", "dino", "y", "model", "prompt"):
            key = f"{split}_{field}"
            if field == "y":
                values = np.concatenate([1 - z[f"{p}_y"] for p in parts])
            else:
                values = np.concatenate([z[f"{p}_{field}"] for p in parts])
            out[key] = values
        print(split, len(out[f"{split}_y"]), "fake", int(out[f"{split}_y"].sum()))
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
