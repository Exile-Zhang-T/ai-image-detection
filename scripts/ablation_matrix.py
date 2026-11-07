"""Ablation matrix harness.

Two modes:

  ``--render-only``
      Render the reference tables already frozen in
      ``experiments/summary_metrics.json``. No data, cache or model is loaded.

  default (run mode)
      Load a combined feature cache (real/biggan/adm/glide), fit the same L2
      logistic probe for each requested feature key, and report AUROC on the seen
      and unseen generators. The default cache is ``features_3shard.npz``
      (pooled over three shards). The run artifact defaults to
      ``experiments/ablation_run.json`` (gitignored), not the curated table at
      ``results/ablation_summary.json``. The cache is gitignored; if it is absent
      the script exits with ``PENDING_ASSET`` instead of inventing numbers.

The script is self-contained on purpose: it does not import ``aidetect``, because
``src/aidetect/data/`` is missing on main and would make a clean clone fail at
import time. Run mode needs numpy and scikit-learn; render-only needs only the
standard library.

Run mode implements the GenImage G-FIX single-key protocol only (50/15/35,
seeds 0-4). It does not implement the WildFake 70/15/15 adapter or late fusion;
those rows must come from a dedicated run or the frozen report.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "experiments" / "summary_metrics.json"
DEFAULT_CACHE = ROOT / "experiments" / "features_3shard.npz"
DEFAULT_OUT = ROOT / "experiments" / "ablation_run.json"
PROTECTED_OUT = ROOT / "results" / "ablation_summary.json"

SOURCES = ("real", "biggan", "adm", "glide")
SEEN_SOURCE = "biggan"
UNSEEN = ("adm", "glide")

SCOPE_CORRECTION = (
    "fusion rows are pooled over three shards (README.md; "
    "replication.pooled), not two-shard; the summary _note's 'two-shard' "
    "matches the layers table, not fusion. Historical GenImage DINO rows are "
    "canonical 128/Lanczos/q90, not native."
)


def _fmt(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.4f}"
    return str(value)


def _row(name: object, values: list[object]) -> str:
    return "| " + " | ".join([str(name)] + [_fmt(v) for v in values]) + " |"


def render_reference(summary_path: Path) -> int:
    """Print the tables already frozen in summary_metrics.json."""
    if not summary_path.is_file():
        print(f"PENDING_ASSET: {summary_path} not found", file=sys.stderr)
        return 2

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    note = data.get("_note")
    print(f"# Reference tables from {summary_path}")
    if note:
        print(f"\n> {note}\n")
        if "two-shard" in note.lower():
            print(f"> **Scope correction:** {SCOPE_CORRECTION}\n")

    fusion = data.get("fusion") or {}
    systems = fusion.get("systems") or []
    if systems:
        print("## Fusion\n")
        print("| System | Seen | ADM | GLIDE |")
        print("|---|---:|---:|---:|")
        for i, name in enumerate(systems):
            values = [
                fusion.get(k, [])[i] if i < len(fusion.get(k, [])) else None
                for k in ("seen", "adm", "glide")
            ]
            print(_row(name, values))
        print()

    layers = data.get("layers") or {}
    layer_ids = layers.get("layer") or []
    if layer_ids:
        print("## Layer-wise transfer\n")
        print("| Layer | Seen | ADM | GLIDE |")
        print("|---|---:|---:|---:|")
        for i, layer in enumerate(layer_ids):
            values = [
                layers.get(k, [])[i] if i < len(layers.get(k, [])) else None
                for k in ("seen", "adm", "glide")
            ]
            print(_row(f"L{layer}", values))
        print()

    pca = data.get("pca") or {}
    dims = pca.get("dims") or []
    if dims:
        print("## PCA dimensionality\n")
        print("| Components | Seen | ADM | GLIDE |")
        print("|---|---:|---:|---:|")
        for i, dim in enumerate(dims):
            values = [
                pca.get(k, [])[i] if i < len(pca.get(k, [])) else None
                for k in ("seen", "adm", "glide")
            ]
            print(_row(dim, values))
        print()

    replication = data.get("replication") or {}
    shards = replication.get("data") or []
    if shards:
        print("## Shard replication\n")
        print("| Data | Seen | ADM | GLIDE |")
        print("|---|---:|---:|---:|")
        for i, shard in enumerate(shards):
            values = [
                replication.get(k, [])[i] if i < len(replication.get(k, [])) else None
                for k in ("seen", "adm", "glide")
            ]
            print(_row(shard, values))
        print()

    print("No new numbers were computed. Run without --render-only to evaluate a cache.")
    return 0


def evaluate_key(z: object, key: str, seeds: int) -> dict:
    """Fit the probe for one feature key and return mean/std AUROC per target."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    real = np.asarray(z["real_y"]).reshape(-1)
    gan = np.asarray(z[f"{SEEN_SOURCE}_y"]).reshape(-1)

    def fit(Xtr, ytr, Xva, yva):
        scaler = StandardScaler().fit(Xtr)
        A, B = scaler.transform(Xtr), scaler.transform(Xva)
        best = None
        for c in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(
                C=c, max_iter=3000, class_weight="balanced"
            ).fit(A, ytr)
            auc = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, scaler, clf)
        return best[1], best[2]

    def decision(scaler, clf, X):
        return scaler.transform(X) @ clf.coef_[0] + clf.intercept_[0]

    out: dict[str, list[float]] = {name: [] for name in ("seen",) + UNSEEN}

    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        nr, ng = len(real), len(gan)
        ri, gi = rng.permutation(nr), rng.permutation(ng)
        rtr, rva, rte = ri[: nr // 2], ri[nr // 2 : int(nr * 0.65)], ri[int(nr * 0.65) :]
        gtr, gva, gte = gi[: ng // 2], gi[ng // 2 : int(ng * 0.65)], gi[int(ng * 0.65) :]

        Xtr = np.concatenate([z[f"real_{key}"][rtr], z[f"{SEEN_SOURCE}_{key}"][gtr]])
        ytr = np.concatenate([real[rtr], gan[gtr]])
        Xva = np.concatenate([z[f"real_{key}"][rva], z[f"{SEEN_SOURCE}_{key}"][gva]])
        yva = np.concatenate([real[rva], gan[gva]])
        scaler, clf = fit(Xtr, ytr, Xva, yva)

        Xte = np.concatenate([z[f"real_{key}"][rte], z[f"{SEEN_SOURCE}_{key}"][gte]])
        yte = np.concatenate([real[rte], gan[gte]])
        out["seen"].append(float(roc_auc_score(yte, decision(scaler, clf, Xte))))

        for target in UNSEEN:
            Xt = z[f"{target}_{key}"]
            yt = np.asarray(z[f"{target}_y"]).reshape(-1)
            n = min(len(Xt), len(yt))
            Xu = np.concatenate([z[f"real_{key}"][rte], Xt[:n]])
            yu = np.concatenate([real[rte], yt[:n]])
            out[target].append(float(roc_auc_score(yu, decision(scaler, clf, Xu))))

    return {
        name: {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values,
        }
        for name, values in out.items()
    }


def print_results(results: dict) -> None:
    print("\n| System | Seen | ADM | GLIDE |")
    print("|---|---:|---:|---:|")
    for key, row in results.items():
        cells = [
            f"{row[target]['mean']:.4f} ± {row[target]['std']:.4f}"
            for target in ("seen",) + UNSEEN
        ]
        print(f"| `{key}` | " + " | ".join(cells) + " |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="render frozen tables from summary_metrics.json; no data needed",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help=f"path to summary_metrics.json (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"path to a combined feature cache (default: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--keys",
        default="l10,dino_patch_std",
        help="comma-separated feature keys that exist in the cache",
    )
    parser.add_argument(
        "--data-id",
        default="repo-2026-10-18",
        help="data identifier recorded in the output",
    )
    parser.add_argument(
        "--protocol",
        default="genimage-50-15-35-pooled-3shard",
        help=(
            "protocol identifier recorded in the output; the default cache is "
            "the 3-shard pooled file, so pass a shard-0 value explicitly for a "
            "shard-0 cache; WildFake 70/15/15 is not implemented here"
        ),
    )
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"JSON output path for a run artifact (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "allow run mode to overwrite the curated table at "
            "results/ablation_summary.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.render_only:
        return render_reference(args.summary)

    if args.out.resolve() == PROTECTED_OUT.resolve() and not args.force:
        print(
            "error: refusing to overwrite the curated table "
            f"{PROTECTED_OUT}; run mode emits a different schema. "
            "Use --out experiments/ablation_run.json, or pass --force to "
            "replace the curated table.",
            file=sys.stderr,
        )
        return 2

    if not args.cache.is_file():
        print(f"PENDING_ASSET: feature cache not found: {args.cache}", file=sys.stderr)
        print(
            "Run with --render-only to render the frozen reference tables.",
            file=sys.stderr,
        )
        return 2

    keys = [key.strip() for key in args.keys.split(",") if key.strip()]
    if not keys:
        print("error: --keys is empty", file=sys.stderr)
        return 2

    if "wildfake" in args.protocol.lower():
        print(
            "PENDING_ADAPTER: the WildFake 70/15/15 protocol is not implemented "
            "in this harness; see docs/ablation-plan.md",
            file=sys.stderr,
        )
        return 2

    import numpy as np

    results: dict[str, dict] = {}
    missing: list[str] = []

    with np.load(args.cache, allow_pickle=False) as z:
        available = set(z.files)
        for key in keys:
            needed = [f"{source}_{key}" for source in SOURCES]
            absent = [name for name in needed if name not in available]
            if absent:
                print(f"PENDING_KEY: {key} (missing {absent[0]})", file=sys.stderr)
                missing.append(key)
                continue
            try:
                results[key] = evaluate_key(z, key, args.seeds)
            except ImportError as exc:
                print(
                    f"error: run mode requires numpy and scikit-learn: {exc}",
                    file=sys.stderr,
                )
                return 2
            print(f"evaluated {key}", file=sys.stderr)

    if not results:
        print("PENDING_ASSET: no requested key could be evaluated", file=sys.stderr)
        return 2

    payload = {
        "status": "ok" if not missing else "partial",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache": str(args.cache),
        "cache_bytes": args.cache.stat().st_size,
        "keys": list(results),
        "missing_keys": missing,
        "data_id": args.data_id,
        "protocol": args.protocol,
        "seed_set": list(range(args.seeds)),
        "protocol_detail": {
            "split": "50/15/35",
            "seeds": args.seeds,
            "metric": "auroc",
            "seen_source": SEEN_SOURCE,
            "unseen_targets": list(UNSEEN),
        },
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print_results(results)
    print(f"\nwrote {args.out} (status: {payload['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
