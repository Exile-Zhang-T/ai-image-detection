"""Download a small condition-balanced WildFake subset via the HF rows API.

The dataset is stored in contiguous group/condition blocks. We use the local
feature cache to locate the exact row ranges, so only the needed image bytes
are transferred.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://datasets-server.huggingface.co/rows"
DEFAULT_GROUPS = ("styleGAN", "starGAN", "DF-GAN", "ffhq", "celebahq", "afhq", "imagenet")


def fetch(offset, length):
    params = {
        "dataset": "buxtcodes/WildFake-Sample",
        "config": "default",
        "split": "train",
        "offset": str(offset),
        "length": str(length),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed {offset}+{length}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    ap.add_argument("--per-condition", type=int, default=10)
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    labels = z["y"].astype(np.int64)
    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.out, "metadata.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    existing = {int(x["row_idx"]) for x in meta}
    for group in args.groups:
        gdir = os.path.join(args.out, group)
        os.makedirs(gdir, exist_ok=True)
        group_idx = np.flatnonzero(groups == group)
        start = int(group_idx[0])
        n_conditions = len(set(conditions[group_idx]))
        need = args.per_condition * n_conditions
        cursor = start
        end = start + need
        while cursor < end:
            take = min(100, end - cursor)
            try:
                data = fetch(cursor, take)
            except RuntimeError:
                take = min(20, take)
                data = fetch(cursor, take)
            rows = data["rows"]
            if len(rows) != take:
                raise RuntimeError(f"{group}: got {len(rows)} at {cursor}")
            for row in rows:
                want = int(row["row_idx"])
                if groups[want] != group:
                    raise RuntimeError(f"group mismatch {want}: {groups[want]} != {group}")
                if want in existing:
                    continue
                value = row["row"]["image_bytes"]
                raw = base64.b64decode(value) if isinstance(value, str) else bytes(value)
                ext = ".png" if raw.startswith(b"\x89PNG") else ".jpg"
                name = f"{want:05d}{ext}"
                path = os.path.join(gdir, name)
                with open(path, "wb") as fh:
                    fh.write(raw)
                meta.append({
                    "row_idx": int(want),
                    "group": group,
                    "condition": str(conditions[want]),
                    "y": int(labels[want]),
                    "path": os.path.relpath(path, args.out),
                    "size": len(raw),
                })
                existing.add(want)
            cursor += take
        print(group, "saved", need, flush=True)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print("saved", len(meta), "images to", args.out)


if __name__ == "__main__":
    main()
