"""Correctness and leakage checks for the whole experimental pipeline.

Each check prints PASS/FAIL. The script exits non-zero if anything fails.
Run: .venv/bin/python -u scripts/verify_pipeline.py
"""

from __future__ import annotations

import io
import os
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.eval.metrics import binary_metrics  # noqa: E402
from aidetect.features.clip import CLIPFeatureExtractor  # noqa: E402
from aidetect.features.spectral import radial_profile, spectral_shape_features  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
FEAT = os.path.join(ROOT, "experiments")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def manual_auc(y, s):
    """Mann-Whitney AUROC computed from ranks, independent of sklearn."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    for i, c in enumerate(cnt):
        if c > 1:
            idx = np.where(inv == i)[0]
            ranks[idx] = ranks[idx].mean()
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def canonicalize(im, size=128, quality=90):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def raw_images(folder, fname, limit):
    path = os.path.join(DATA, folder, fname)
    return [s.image for s in iter_parquet(path, source=folder, label=1, limit=limit)]


def main() -> int:
    # 1. metric implementation
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(200), np.ones(200)]
    s = np.r_[rng.normal(0, 1, 200), rng.normal(1.2, 1, 200)]
    a1, a2 = roc_auc_score(y, s), manual_auc(y, s)
    check("AUROC: sklearn vs rank implementation", abs(a1 - a2) < 1e-9, f"{a1:.6f} vs {a2:.6f}")
    p = 1 / (1 + np.exp(-s))
    check("AUROC: metric wrapper", abs(binary_metrics(y, p)["auroc"] - a1) < 1e-9)

    # 2. cached feature sanity
    for fn in ["features_canon128_lanczos.npz", "features_clip_layers_fine.npz", "features_dino.npz"]:
        p = os.path.join(FEAT, fn)
        if not os.path.exists(p):
            check(f"cache exists: {fn}", False)
            continue
        z = np.load(p)
        arrs = [z[k] for k in z.files if not k.endswith("_y") and not k.endswith("_class_id")]
        finite = all(np.isfinite(a).all() for a in arrs)
        check(f"cache finite: {fn}", finite)
        probe_key = "global" if "real_global" in z.files else ("l10" if "real_l10" in z.files else "dino")
        same = all(len(z[k[:-2] + "_" + probe_key]) == len(z[k])
                   for k in z.files if k.endswith("_y") and
                   (k[:-2] + "_" + probe_key) in z.files)
        check(f"cache labels align: {fn}", same)

    # 3. split disjointness (same construction as multiseed_eval)
    z = np.load(os.path.join(FEAT, "features_clip_layers_fine.npz"))
    for seed in range(5):
        r = np.random.RandomState(seed)
        ri = r.permutation(len(z["real_y"]))
        gi = r.permutation(len(z["biggan_y"]))
        rtr, rva, rte = ri[: len(ri) // 2], ri[len(ri) // 2: int(len(ri) * 0.65)], ri[int(len(ri) * 0.65):]
        gtr, gva, gte = gi[: len(gi) // 2], gi[len(gi) // 2: int(len(gi) * 0.65)], gi[int(len(gi) * 0.65):]
        ok = (len(set(rtr) & set(rva)) == 0 and len(set(rtr) & set(rte)) == 0
              and len(set(rva) & set(rte)) == 0 and len(set(gtr) & set(gva)) == 0
              and len(set(gtr) & set(gte)) == 0 and len(set(gva) & set(gte)) == 0)
        check(f"split disjointness seed {seed}", ok)

    # 4. label-shuffle control: AUROC must be near chance
    Xr, Xg = z["real_l10"], z["biggan_l10"]
    r = np.random.RandomState(0)
    ri, gi = r.permutation(len(Xr)), r.permutation(len(Xg))
    n = min(len(ri), len(gi))
    X = np.r_[Xr[ri[:n]], Xg[gi[:n]]]
    ytrue = np.r_[np.zeros(n), np.ones(n)]
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    shuffled = []
    for s in range(20):
        yp = r.permutation(ytrue)
        clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(Xs, yp)
        shuffled.append(roc_auc_score(ytrue, clf.predict_proba(Xs)[:, 1]))
    mean_auc = float(np.mean(shuffled))
    check("label-shuffle control near chance", abs(mean_auc - 0.5) < 0.02,
          f"mean AUROC over 20 shuffles = {mean_auc:.3f}")

    # 5. real-vs-real negative control: learn an arbitrary split of real images,
    # then test on disjoint real images. Should be near chance.
    idx = r.permutation(len(Xr))
    q = len(idx) // 4
    A1, A2, B1, B2 = idx[:q], idx[q:2 * q], idx[2 * q:3 * q], idx[3 * q:]
    Xtr = np.r_[Xr[A1], Xr[B1]]
    ytr = np.r_[np.zeros(len(A1)), np.ones(len(B1))]
    Xte = np.r_[Xr[A2], Xr[B2]]
    yte = np.r_[np.zeros(len(A2)), np.ones(len(B2))]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    real_auc = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
    check("real-vs-real negative control near 0.5", abs(real_auc - 0.5) < 0.08,
          f"held-out AUROC = {real_auc:.3f}")

    # 6. CLIP determinism and batch-size invariance
    imgs = raw_images("GenImage_BigGAN", "train-00000-of-00008.parquet", 12)
    imgs = [canonicalize(i) for i in imgs]
    ex = CLIPFeatureExtractor()
    f1 = ex.extract(imgs, batch_size=4)["global"]
    f2 = ex.extract(imgs, batch_size=4)["global"]
    f3 = ex.extract(imgs, batch_size=12)["global"]
    check("CLIP determinism", np.abs(f1 - f2).max() < 1e-5, f"max diff {np.abs(f1 - f2).max():.2e}")
    check("CLIP batch-size invariance", np.abs(f1 - f3).max() < 1e-4,
          f"max diff {np.abs(f1 - f3).max():.2e}")

    # 7. spectral sanity: a synthetic sinusoid at a known frequency
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    f0 = 0.35  # cycles/pixel, 0.7 of Nyquist
    tone = 0.5 + 0.25 * np.sin(2 * np.pi * f0 * xx)
    tone_img = Image.fromarray((np.clip(tone, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    g = np.asarray(tone_img.convert("L"), float) - 127.5
    # match the production pipeline: Hann window to suppress rectangular leakage
    g = g * np.hanning(size)[:, None] * np.hanning(size)[None, :]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    prof = radial_profile(np.log1p(spec), 128)
    freqs = np.linspace(0, 1, 128)
    lo = np.searchsorted(freqs, 0.4)
    peak = freqs[lo + int(np.argmax(prof[lo:]))]
    check("spectral peak at known frequency", abs(peak - 0.7) < 0.06,
          f"peak {peak:.3f} vs expected 0.700 (fraction of Nyquist)")

    # 8. spectral shape features: length and finite
    sf = spectral_shape_features(tone_img)
    check("spectral feature shape/finite", sf.shape == (68,) and np.isfinite(sf).all(), str(sf.shape))

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
