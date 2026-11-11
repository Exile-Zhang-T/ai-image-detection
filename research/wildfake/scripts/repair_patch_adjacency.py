"""Replace the old, incorrectly indexed horizontal-adjacency columns."""

from __future__ import annotations

import argparse

import numpy as np


def adjacency_stats(tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Compute horizontal/vertical neighbour cosine statistics per image."""
    t = tokens.astype(np.float32)
    norm = np.linalg.norm(t, axis=2, keepdims=True)
    tn = t / np.maximum(norm, 1e-8)
    side = int(round(np.sqrt(t.shape[1])))
    if side * side != t.shape[1]:
        raise ValueError(f"token count {t.shape[1]} is not a square grid")
    grid = tn.reshape(len(t), side, side, -1)
    h = np.sum(grid[:, :, :-1] * grid[:, :, 1:], axis=-1)
    v = np.sum(grid[:, :-1] * grid[:, 1:], axis=-1)
    return {
        "adj_h_mean": h.mean((1, 2)),
        "adj_h_std": h.std((1, 2)),
        "adj_v_mean": v.mean((1, 2)),
        "adj_v_std": v.std((1, 2)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--tokens")
    ap.add_argument("--adjacency")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.features, allow_pickle=True)
    feats = z["features"].astype(np.float32).copy()
    if feats.shape[1] < 24:
        raise ValueError("expected at least 24 patch features")

    if args.tokens:
        t = np.load(args.tokens, allow_pickle=True)
        if "row_idx" in z.files and "row_idx" in t.files:
            if not np.array_equal(z["row_idx"], t["row_idx"]):
                raise ValueError("feature and token row indices differ")
        adj = adjacency_stats(t["tokens"])
    elif args.adjacency:
        t = np.load(args.adjacency, allow_pickle=True)
        if "index" in z.files and "index" in t.files:
            idx = t["index"].astype(np.int64)
            adj = {
                k: t[k].astype(np.float32)[idx]
                for k in ("adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std")
            }
        else:
            adj = {
                k: t[k].astype(np.float32)
                for k in ("adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std")
            }
    else:
        raise ValueError("provide --tokens or --adjacency")

    for j, key in enumerate(
        ("adj_h_mean", "adj_h_std", "adj_v_mean", "adj_v_std"), start=20
    ):
        if len(adj[key]) != len(feats):
            raise ValueError(f"{key} has wrong number of rows")
        feats[:, j] = adj[key]

    out = {k: z[k] for k in z.files if k != "features"}
    out["features"] = feats
    np.savez_compressed(args.out, **out)
    print("wrote", args.out, feats.shape)


if __name__ == "__main__":
    main()
