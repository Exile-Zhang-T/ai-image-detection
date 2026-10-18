"""Pilot: frozen CLIP features + spectral features, seen vs unseen generators.

Train on ImageNet validation (real) + BigGAN (synthetic).
Test on held-out BigGAN (seen generator) and on ADM / GLIDE (unseen).

This is intentionally a *measurement* script: identical features, several
decision rules, fixed splits. See docs/research-plan.md.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.eval.metrics import binary_metrics  # noqa: E402
from aidetect.features.clip import CLIPFeatureExtractor  # noqa: E402
from aidetect.features.spectral import spectral_features  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")

SOURCES = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
    "vqdm": ("GenImage_VQDM", "train-00000-of-00032.parquet", 1),
}


def canonicalize(im, size: int, quality: int, resample: str = "bilinear", cycles: int = 1):
    """Put every image through the same container and resolution.

    The raw GenImage mirror is strongly confounded: real images are JPEG at
    ~500x377 while synthetic images are PNG at 128 or 256. Without this step a
    classifier can separate the classes from the container format alone.
    """
    kernels = {"bilinear": Image.BILINEAR, "lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC}
    im = im.convert("RGB").resize((size, size), kernels.get(resample, Image.BILINEAR))
    for _ in range(cycles):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


def extract(source: str, limit: int, batch_size: int, clip: CLIPFeatureExtractor,
            canonical_size: int | None, jpeg_quality: int, resample: str, cycles: int):
    folder, fname, label = SOURCES[source]
    path = os.path.join(DATA, folder, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    g, pm, ps, sp, ys, cids = [], [], [], [], [], []
    buf, n = [], 0
    for sample in iter_parquet(path, source=source, label=label, limit=limit):
        im = sample.image.convert("RGB")
        if canonical_size:
            im = canonicalize(im, canonical_size, jpeg_quality, resample, cycles)
        sp.append(spectral_features(im, size=canonical_size or 256))
        buf.append(im)
        ys.append(label)
        cids.append(sample.class_id if sample.class_id is not None else -1)
        n += 1
        if len(buf) >= batch_size:
            feats = clip.extract(buf, batch_size=batch_size)
            g.append(feats["global"]); pm.append(feats["patch_mean"]); ps.append(feats["patch_std"])
            buf.clear()
            print(f"  {source}: {n} images", flush=True)
    if buf:
        feats = clip.extract(buf, batch_size=batch_size)
        g.append(feats["global"]); pm.append(feats["patch_mean"]); ps.append(feats["patch_std"])

    return {
        "global": np.concatenate(g, 0),
        "patch_mean": np.concatenate(pm, 0),
        "patch_std": np.concatenate(ps, 0),
        "spectral": np.asarray(sp),
        "y": np.asarray(ys),
        "class_id": np.asarray(cids),
    }


def fit_probe(Xtr, ytr, Xva, yva, kind: str = "linear"):
    """Fit a classifier on standardised features, choosing C on validation."""
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(A, ytr)
        score = binary_metrics(yva, clf.predict_proba(B)[:, 1])["auroc"]
        if best is None or score > best[0]:
            best = (score, C, clf)
    return sc, best[2], best[1]


def evaluate(sc, clf, X, y):
    scores = clf.predict_proba(sc.transform(X))[:, 1]
    return binary_metrics(y, scores)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-real", type=int, default=3000)
    ap.add_argument("--limit-train-gen", type=int, default=2500)
    ap.add_argument("--limit-unseen", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--canonical-size", type=int, default=128,
                    help="resize+JPEG-reencode every image; 0 disables")
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--resample", default="bilinear", choices=["bilinear", "lanczos", "bicubic"])
    ap.add_argument("--jpeg-cycles", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pilot_results.json"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "pilot_features.npz"))
    ap.add_argument("--sources", default="real,biggan,adm,glide")
    args = ap.parse_args()
    canonical_size = args.canonical_size or None

    clip = CLIPFeatureExtractor()
    print("device:", clip.device)

    feats = {}
    limits = {"real": args.limit_real, "biggan": args.limit_train_gen}
    for name in [x.strip() for x in args.sources.split(",") if x.strip()]:
        lim = limits.get(name, args.limit_unseen)
        print(f"[extract] {name} (limit={lim})")
        feats[name] = extract(name, lim, args.batch_size, clip,
                              canonical_size, args.jpeg_quality, args.resample,
                              args.jpeg_cycles)

    # deterministic split of the *seen* training material
    rng = np.random.RandomState(0)

    def split_seen(d, n_train, n_val):
        idx = rng.permutation(len(d["y"]))
        tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
        return tr, va, te

    real = feats["real"]
    gan = feats["biggan"]
    n_real_train = int(0.5 * len(real["y"]))
    n_real_val = int(0.15 * len(real["y"]))
    n_gan_train = int(0.6 * len(gan["y"]))
    n_gan_val = int(0.15 * len(gan["y"]))
    ri_tr, ri_va, ri_te = split_seen(real, n_real_train, n_real_val)
    gi_tr, gi_va, gi_te = split_seen(gan, n_gan_train, n_gan_val)

    results = {}
    for key in ["global", "patch_mean", "patch_std", "spectral"]:
        Xtr = np.concatenate([real[key][ri_tr], gan[key][gi_tr]], 0)
        ytr = np.concatenate([real["y"][ri_tr], gan["y"][gi_tr]], 0)
        Xva = np.concatenate([real[key][ri_va], gan[key][gi_va]], 0)
        yva = np.concatenate([real["y"][ri_va], gan["y"][gi_va]], 0)
        sc, clf, C = fit_probe(Xtr, ytr, Xva, yva)

        seen_X = np.concatenate([real[key][ri_te], gan[key][gi_te]], 0)
        seen_y = np.concatenate([real["y"][ri_te], gan["y"][gi_te]], 0)
        results[key] = {
            "C": C,
            "seen_biggan": evaluate(sc, clf, seen_X, seen_y),
        }
        # unseen generators share the held-out real images
        for unseen in ["adm", "glide"]:
            d = feats[unseen]
            X = np.concatenate([real[key][ri_te], d[key]], 0)
            y = np.concatenate([real["y"][ri_te], d["y"]], 0)
            results[key][f"unseen_{unseen}"] = evaluate(sc, clf, X, y)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    if args.cache:
        os.makedirs(os.path.dirname(args.cache), exist_ok=True)
        np.savez_compressed(
            args.cache,
            **{f"{src}_{key}": val for src, d in feats.items()
               for key, val in d.items()},
        )
        print(f"cached features -> {args.cache}")

    print("\n=== AUROC ===")
    print(f"{'features':12s} {'seen-BigGAN':>12s} {'unseen-ADM':>11s} {'unseen-GLIDE':>13s}")
    for key, r in results.items():
        print(f"{key:12s} {r['seen_biggan']['auroc']:12.4f} "
              f"{r['unseen_adm']['auroc']:11.4f} {r['unseen_glide']['auroc']:13.4f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
