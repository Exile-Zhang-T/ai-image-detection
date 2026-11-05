"""One-class detection on a real-image feature manifold.

The three primary detectors are fitted without any synthetic images:

1. Ledoit-Wolf Gaussian (squared Mahalanobis distance)
2. PCA Gaussian (negative log-likelihood with an isotropic residual tail)
3. Local kNN manifold distance

A logistic probe trained on real + BigGAN is evaluated on exactly the same
rows. The script also performs leave-one-shard-out replication, paired
bootstrap comparisons, and the negative controls fixed in the mechanism
document.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(
    os.path.dirname(os.path.dirname(HERE)),
    "ai-image-detection",
    "experiments",
    "features_3shard.npz",
)
SOURCES = ("real", "biggan", "adm", "glide")
PCA_DIMS = (16, 32, 64, 128, 256, 384)


def features(z: np.lib.npyio.NpzFile, source: str, idx: np.ndarray | slice) -> np.ndarray:
    """Return the frozen CLIP + DINO representation for selected rows."""
    return np.c_[z[source + "_l10"][idx], z[source + "_dino_patch_std"][idx]]


def metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Metrics with the convention that a larger score means more fake."""
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "tpr_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
    }


class ShrinkageGaussian:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.cov = LedoitWolf(assume_centered=False)

    def fit(self, x: np.ndarray) -> "ShrinkageGaussian":
        xs = self.scaler.fit_transform(x)
        self.cov.fit(xs)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x) - self.cov.location_
        return np.einsum("ij,jk,ik->i", xs, self.cov.precision_, xs)


class PCAGaussian:
    """Gaussian in leading PCA coordinates plus an isotropic residual tail."""

    def __init__(self, max_components: int = max(PCA_DIMS)) -> None:
        self.max_components = max_components
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.k: int | None = None
        self.variances: np.ndarray | None = None
        self.residual_variance: float | None = None

    def _fit_pca(self, x: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x)
        return self.pca.transform(xs)

    def _nll(self, x: np.ndarray, k: int) -> np.ndarray:
        assert self.pca is not None
        assert self.variances is not None
        assert self.residual_variance is not None
        xs = self.scaler.transform(x)
        scores = self.pca.transform(xs)
        reconstruction = self.pca.inverse_transform(scores)
        residual_energy = np.sum((xs - reconstruction) ** 2, axis=1)
        leading = np.sum(
            scores[:, :k] ** 2 / self.variances[:k]
            + np.log(self.variances[:k]),
            axis=1,
        )
        tail = (
            residual_energy / self.residual_variance
            + (xs.shape[1] - k) * np.log(self.residual_variance)
        )
        return 0.5 * (leading + tail)

    def fit(self, x: np.ndarray, x_val: np.ndarray) -> "PCAGaussian":
        self.scaler.fit(x)
        xs = self.scaler.transform(x)
        self.pca = PCA(n_components=self.max_components, svd_solver="randomized",
                        random_state=0).fit(xs)
        train_scores = self.pca.transform(xs)
        train_reconstruction = self.pca.inverse_transform(train_scores)
        train_residual = np.sum((xs - train_reconstruction) ** 2, axis=1)

        choices: list[tuple[float, int]] = []
        d = xs.shape[1]
        for k in PCA_DIMS:
            self.variances = np.var(train_scores[:, :k], axis=0, ddof=0)
            self.variances = np.maximum(self.variances, 1e-8)
            self.residual_variance = float(train_residual.mean() / (d - k))
            self.residual_variance = max(self.residual_variance, 1e-8)
            choices.append((float(self._nll(x_val, k).mean()), k))
        _, self.k = min(choices)

        self.variances = np.var(train_scores[:, : self.k], axis=0, ddof=0)
        self.variances = np.maximum(self.variances, 1e-8)
        self.residual_variance = float(train_residual.mean() / (d - self.k))
        self.residual_variance = max(self.residual_variance, 1e-8)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        assert self.k is not None
        return self._nll(x, self.k)


class KNNManifold:
    def __init__(self, k: int = 10, variance: float = 0.95) -> None:
        self.k = k
        self.variance = variance
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.nn: NearestNeighbors | None = None

    def fit(self, x: np.ndarray) -> "KNNManifold":
        xs = self.scaler.fit_transform(x)
        self.pca = PCA(n_components=self.variance, svd_solver="full").fit(xs)
        zs = self.pca.transform(xs)
        self.nn = NearestNeighbors(n_neighbors=self.k, n_jobs=-1).fit(zs)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        assert self.pca is not None and self.nn is not None
        z = self.pca.transform(self.scaler.transform(x))
        distance, _ = self.nn.kneighbors(z, n_neighbors=self.k)
        return distance[:, -1]


def fit_supervised(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression, float]:
    scaler = StandardScaler().fit(x_train)
    train = scaler.transform(x_train)
    val = scaler.transform(x_val)
    best: tuple[float, float, LogisticRegression] | None = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c,
            max_iter=4000,
            class_weight="balanced",
            random_state=seed,
        ).fit(train, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(val)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, c, clf)
    assert best is not None
    return scaler, best[2], best[1]


def supervised_score(
    scaler: StandardScaler,
    clf: LogisticRegression,
    x: np.ndarray,
) -> np.ndarray:
    return clf.predict_proba(scaler.transform(x))[:, 1]


def paired_bootstrap(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Paired bootstrap for AUROC(a) - AUROC(b)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        take = rng.randint(0, n, n)
        yy = y[take]
        if yy.min() == yy.max():
            deltas[i] = 0.0
            continue
        deltas[i] = roc_auc_score(yy, score_a[take]) - roc_auc_score(yy, score_b[take])
    return {
        "mean": float(deltas.mean()),
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "p_le_zero": float(np.mean(deltas <= 0)),
    }


def fit_one_class(
    real_fit: np.ndarray,
    real_val: np.ndarray,
) -> tuple[ShrinkageGaussian, PCAGaussian, KNNManifold]:
    gaussian = ShrinkageGaussian().fit(real_fit)
    pca_gaussian = PCAGaussian().fit(real_fit, real_val)
    knn = KNNManifold().fit(real_fit)
    return gaussian, pca_gaussian, knn


def evaluate_targets(
    z: np.lib.npyio.NpzFile,
    real_test_idx: np.ndarray,
    fake_idx: dict[str, np.ndarray],
    models: dict[str, Any],
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    real_test = features(z, "real", real_test_idx)
    out: dict[str, Any] = {}
    for target, idx in fake_idx.items():
        fake = features(z, target, idx)
        x = np.r_[real_test, fake]
        y = np.r_[np.zeros(len(real_test)), np.ones(len(fake))]
        target_scores = {name: model.score(x) for name, model in models["oneclass"].items()}
        target_scores["supervised"] = supervised_score(models["scaler"], models["clf"], x)
        rows: dict[str, Any] = {
            name: metrics(y, score) for name, score in target_scores.items()
        }
        best_oneclass = max(
            ("gaussian", "pca_gaussian", "knn"),
            key=lambda name: rows[name]["auroc"],
        )
        rows["best_oneclass"] = best_oneclass
        rows["paired_vs_supervised"] = paired_bootstrap(
            y,
            target_scores[best_oneclass],
            target_scores["supervised"],
            n_boot=bootstrap,
            seed=seed,
        )
        out[target] = rows
    return out


def run_pooled(z: np.lib.npyio.NpzFile, seeds: int, bootstrap: int) -> dict[str, Any]:
    n_real = len(z["real_y"])
    n_biggan = len(z["biggan_y"])
    all_targets = {
        "biggan": np.arange(n_biggan),
        "adm": np.arange(len(z["adm_y"])),
        "glide": np.arange(len(z["glide_y"])),
    }
    runs: list[dict[str, Any]] = []
    controls: list[dict[str, float]] = []

    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri = rng.permutation(n_real)
        gi = rng.permutation(n_biggan)
        rtr, rva, rte = (
            ri[: n_real // 2],
            ri[n_real // 2: int(n_real * 0.65)],
            ri[int(n_real * 0.65):],
        )
        gtr, gva, gte = (
            gi[: n_biggan // 2],
            gi[n_biggan // 2: int(n_biggan * 0.65)],
            gi[int(n_biggan * 0.65):],
        )

        real_fit = features(z, "real", rtr)
        real_val = features(z, "real", rva)
        oneclass = fit_one_class(real_fit, real_val)
        x_train = np.r_[real_fit, features(z, "biggan", gtr)]
        y_train = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        x_val = np.r_[real_val, features(z, "biggan", gva)]
        y_val = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
        scaler, clf, c = fit_supervised(x_train, y_train, x_val, y_val, seed)
        models = {
            "oneclass": {
                "gaussian": oneclass[0],
                "pca_gaussian": oneclass[1],
                "knn": oneclass[2],
            },
            "scaler": scaler,
            "clf": clf,
        }
        fake_idx = dict(all_targets)
        fake_idx["biggan"] = gte
        result = evaluate_targets(z, rte, fake_idx, models, bootstrap, seed)
        result["chosen"] = {
            "supervised_C": c,
            "pca_gaussian_k": oneclass[1].k,
            "knn_pca_components": int(oneclass[2].pca.n_components_),
        }
        runs.append(result)

        # Both sides are real: there is no true label for the detector to find.
        holdout = features(z, "real", rte)
        cut = len(holdout) // 2
        real_control_score = oneclass[0].score(holdout)
        controls.append(
            metrics(
                np.r_[np.zeros(cut), np.ones(len(holdout) - cut)],
                real_control_score,
            )
        )

    summary: dict[str, Any] = {"runs": runs, "real_vs_real_control": controls}
    for target in ("biggan", "adm", "glide"):
        by_model = {}
        for model in ("gaussian", "pca_gaussian", "knn", "supervised"):
            by_model[model] = {}
            for metric in ("auroc", "ap", "tpr_at_1pct_fpr"):
                values = np.asarray([r[target][model][metric] for r in runs])
                by_model[model][metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "values": values.tolist(),
                }
        summary[target] = by_model
    return summary


def split_two_shard_fit(
    real_idx: np.ndarray,
    fake_idx: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    """Hold out 20% of two complete shards for real-only model selection."""
    rng = np.random.RandomState(seed)
    rp, gp = rng.permutation(real_idx), rng.permutation(fake_idx)
    rcut, gcut = int(0.2 * len(rp)), int(0.2 * len(gp))
    return {
        "real_val": rp[:rcut],
        "real_fit": rp[rcut:],
        "fake_val": gp[:gcut],
        "fake_fit": gp[gcut:],
    }


def run_shard_holdout(z: np.lib.npyio.NpzFile, bootstrap: int) -> dict[str, Any]:
    real_blocks = [np.arange(i * 3000, (i + 1) * 3000) for i in range(3)]
    adm_blocks = [np.arange(i * 3000, (i + 1) * 3000) for i in range(3)]
    glide_blocks = [np.arange(i * 3000, (i + 1) * 3000) for i in range(3)]
    biggan_blocks = [np.arange(i * 4000, (i + 1) * 4000) for i in range(3)]
    runs: dict[str, Any] = {}

    for held_out in range(3):
        fit_shards = [i for i in range(3) if i != held_out]
        split = split_two_shard_fit(
            np.concatenate([real_blocks[i] for i in fit_shards]),
            np.concatenate([biggan_blocks[i] for i in fit_shards]),
            seed=100 + held_out,
        )
        real_fit = features(z, "real", split["real_fit"])
        real_val = features(z, "real", split["real_val"])
        oneclass = fit_one_class(real_fit, real_val)
        x_train = np.r_[real_fit, features(z, "biggan", split["fake_fit"])]
        y_train = np.r_[np.zeros(len(split["real_fit"])), np.ones(len(split["fake_fit"]))]
        x_val = np.r_[real_val, features(z, "biggan", split["fake_val"])]
        y_val = np.r_[np.zeros(len(split["real_val"])), np.ones(len(split["fake_val"]))]
        scaler, clf, c = fit_supervised(x_train, y_train, x_val, y_val, held_out)
        models = {
            "oneclass": {
                "gaussian": oneclass[0],
                "pca_gaussian": oneclass[1],
                "knn": oneclass[2],
            },
            "scaler": scaler,
            "clf": clf,
        }
        target_idx = {
            "biggan": biggan_blocks[held_out],
            "adm": adm_blocks[held_out],
            "glide": glide_blocks[held_out],
        }
        result = evaluate_targets(
            z,
            real_blocks[held_out],
            target_idx,
            models,
            bootstrap=bootstrap,
            seed=200 + held_out,
        )
        result["chosen"] = {
            "supervised_C": c,
            "pca_gaussian_k": oneclass[1].k,
            "knn_pca_components": int(oneclass[2].pca.n_components_),
        }
        runs[str(held_out)] = result
    return runs


def summarize_holdout(holdout: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for model in ("gaussian", "pca_gaussian", "knn", "supervised"):
            values = np.asarray(
                [holdout[s][target][model]["auroc"] for s in ("0", "1", "2")]
            )
            summary[target][model] = {
                "mean": float(values.mean()),
                "range": float(values.max() - values.min()),
                "values": values.tolist(),
            }
    return summary


def print_summary(pooled: dict[str, Any], holdout_summary: dict[str, Any]) -> None:
    print("\n=== pooled, mean +/- std over 5 seeds ===")
    print(f"{'target':8s} {'model':14s} {'AUROC':>16s} {'AP':>16s} {'TPR@1%FPR':>16s}")
    for target in ("biggan", "adm", "glide"):
        for model in ("gaussian", "pca_gaussian", "knn", "supervised"):
            row = pooled[target][model]
            cells = []
            for metric in ("auroc", "ap", "tpr_at_1pct_fpr"):
                cells.append(
                    f"{row[metric]['mean']:.4f}+-{row[metric]['std']:.4f}"
                )
            print(f"{target:8s} {model:14s} " + " ".join(f"{c:>16s}" for c in cells))

    print("\n=== leave-one-shard-out: mean [s0, s1, s2] ===")
    print(f"{'target':8s} {'model':14s} {'AUROC mean':>12s} {'range':>8s}  values")
    for target in ("biggan", "adm", "glide"):
        for model in ("gaussian", "pca_gaussian", "knn", "supervised"):
            row = holdout_summary[target][model]
            values = ", ".join(f"{v:.3f}" for v in row["values"])
            print(
                f"{target:8s} {model:14s} {row['mean']:12.4f} "
                f"{row['range']:8.4f}  [{values}]"
            )

    control = np.asarray([r["auroc"] for r in pooled["real_vs_real_control"]])
    print(f"\nreal-vs-real control AUROC: {control.mean():.4f} +/- {control.std():.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "real_manifold.json"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    z = np.load(args.cache)
    pooled = run_pooled(z, args.seeds, args.bootstrap)
    holdout = run_shard_holdout(z, args.bootstrap)
    output = {
        "protocol": {
            "cache": args.cache,
            "seeds": args.seeds,
            "bootstrap": args.bootstrap,
            "features": "CLIP L10 768d + DINOv2 patch std 384d",
        },
        "pooled": pooled,
        "leave_one_shard_out": holdout,
        "holdout_summary": summarize_holdout(holdout),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print_summary(pooled, output["holdout_summary"])
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
