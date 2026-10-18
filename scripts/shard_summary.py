"""Aggregate multi-seed results across independent data shards.

Each input JSON is the output of multiseed_eval.py for one shard. The script
reports the per-shard AUROC and the mean +- std across shards, which is the
uncertainty that matters when the data change.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--key", default="l10")
    args = ap.parse_args()

    shards = []
    for p in args.inputs:
        d = json.load(open(p))
        if args.key not in d:
            print(f"[skip] {p}: no key {args.key}")
            continue
        shards.append((os.path.basename(p), d[args.key]))
    if not shards:
        print("no inputs")
        return 1

    splits = ["seen", "adm", "glide"]
    print(f"{'shard':34s} " + " ".join(f"{s:>10s}" for s in splits))
    for name, r in shards:
        print(f"{name:34s} " + " ".join(f"{np.mean(r[s]):10.4f}" for s in splits))
    print(f"{'mean +- std across shards':34s}")
    for s in splits:
        vals = np.array([np.mean(r[s]) for _, r in shards])
        print(f"  {s:10s} {vals.mean():.4f} +- {vals.std():.4f}  "
              f"range [{vals.min():.4f}, {vals.max():.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
