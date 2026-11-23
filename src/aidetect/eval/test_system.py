"""YR's dependency-light evaluation core; 1=AI, strict score > threshold.

Diagnostics describe supplied scores; they neither fit a calibrator nor tune the
frozen checkpoint. Conditions are evaluated separately, never pooled.
"""
from __future__ import annotations

import base64
import io
import math
import warnings

import numpy as np
from PIL import Image, ImageFilter

CONDITIONS = {
    "clean": "原图", "jpeg70": "JPEG Q70", "jpeg40": "JPEG Q40",
    "resize50": "缩放 50%", "resize25": "缩放 25%",
    "blur15": "模糊 σ1.5", "blur30": "模糊 σ3.0", "noise05": "噪声 σ0.05",
}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000


def decode_image(encoded: str) -> tuple[Image.Image, bytes]:
    if not isinstance(encoded, str) or len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 100:
        raise ValueError("图片超过 12 MB 限制")
    try:
        raw = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("图片超过 12 MB 限制")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise ValueError("仅支持 JPEG 和 PNG")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("图片超过 1600 万像素限制")
                image.load()
                return image.convert("RGB"), raw
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("无法读取图片，请使用有效的 JPEG/PNG") from exc


def transform(image: Image.Image, condition: str, seed: int = 0) -> Image.Image:
    """Apply native-image corruption before the detector's branch processors."""
    if condition not in CONDITIONS:
        raise ValueError("未知退化条件")
    image = image.convert("RGB")
    if condition == "clean":
        return image.copy()
    if condition.startswith("jpeg"):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=int(condition[4:]))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    if condition.startswith("resize"):
        fraction = int(condition[6:]) / 100
        size = tuple(max(1, int(v * fraction)) for v in image.size)
        return image.resize(size, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
    if condition.startswith("blur"):
        return image.filter(ImageFilter.GaussianBlur(int(condition[4:]) / 10))
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image, dtype=np.float32) / 255
    pixels = np.clip(pixels + rng.normal(0, 0.05, pixels.shape), 0, 1)
    return Image.fromarray((pixels * 255).astype(np.uint8))


def thumbnail(image: Image.Image) -> str:
    image = image.copy()
    image.thumbnail((640, 640))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_rows(rows: list[dict]) -> list[dict]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 50000:
        raise ValueError("需要 1–50000 条预测记录")
    result, keys, identity_splits, identity_labels, versions = [], set(), {}, {}, set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"第 {i+1} 行不是对象")
        try:
            score = float(row["model_score"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"第 {i+1} 行缺少有效 model_score") from exc
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"第 {i+1} 行分数必须在 [0,1]")
        raw_label = row.get("label")
        label_map = {"real": 0, "ai": 1, "fake": 1, "0": 0, "1": 1, "": None, "unknown": None}
        if raw_label is None:
            label = None
        else:
            label_key = str(raw_label).lower().strip()
            if label_key not in label_map:
                raise ValueError(f"第 {i+1} 行 label 必须为 real/ai/0/1/unknown")
            label = label_map[label_key]
        clean = {
            "sample_id": str(row.get("sample_id") or f"row-{i+1}")[:200],
            "filename": str(row.get("filename", ""))[:200],
            "model_score": score, "label": label,
            "group": str(row.get("group") or "未分组")[:100],
            "condition": str(row.get("condition") or "clean")[:100],
            "split": str(row.get("split") or "test")[:40],
            "model_version": str(row.get("model_version") or "unspecified")[:150],
        }
        key = (clean["sample_id"], clean["condition"])
        if key in keys:
            raise ValueError("同一样本与条件重复；请先去重")
        keys.add(key)
        identity = clean["sample_id"]
        if identity in identity_splits and identity_splits[identity] != clean["split"]:
            raise ValueError("同一样本的退化版本跨越不同划分，存在泄漏风险")
        if identity in identity_labels and identity_labels[identity] != label:
            raise ValueError("同一样本在不同条件下的标签不一致")
        identity_splits[identity], identity_labels[identity] = clean["split"], label
        versions.add(clean["model_version"])
        result.append(clean)
    if len(versions) != 1:
        raise ValueError("一次分析只能包含一个 model_version，请分开导入")
    if len({r["condition"] for r in result}) > 32 or len({r["group"] for r in result}) > 200:
        raise ValueError("一次分析最多包含 32 种条件、200 个分组")
    return result


def binary_metrics(rows: list[dict], threshold: float) -> dict:
    labeled = [r for r in rows if r["label"] is not None]
    if not labeled:
        return {"n": len(rows), "labeled": 0, "auroc": None, "fpr": None, "tpr": None,
                "accuracy": None, "balanced_accuracy": None, "brier": None, "ece": None,
                "confusion": {"tn": 0, "fp": 0, "fn": 0, "tp": 0}, "roc": [], "reliability": [], "selective": []}
    y = np.array([r["label"] for r in labeled], dtype=int)
    s = np.array([r["model_score"] for r in labeled])
    p = s > threshold
    tn, fp = int(np.sum((y == 0) & ~p)), int(np.sum((y == 0) & p))
    fn, tp = int(np.sum((y == 1) & ~p)), int(np.sum((y == 1) & p))
    nreal, nai = tn + fp, fn + tp
    roc, auc = [], None
    if nreal and nai:
        order = np.argsort(-s, kind="stable")
        sy, ss = y[order], s[order]
        ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
        tpr = np.r_[0, np.cumsum(sy)[ends] / nai]
        fpr = np.r_[0, np.cumsum(1 - sy)[ends] / nreal]
        auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        # Retain exact AUC, downsample only the display curve.
        ix = np.unique(np.linspace(0, len(fpr)-1, min(200, len(fpr))).astype(int))
        roc = [[float(fpr[j]), float(tpr[j])] for j in ix]
    reliability, ece = [], 0.0
    bins = np.minimum((s * 10).astype(int), 9)
    for b in range(10):
        mask = bins == b
        count = int(mask.sum())
        confidence = float(s[mask].mean()) if count else None
        frequency = float(y[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(confidence - frequency)
        reliability.append({"low": b/10, "high": (b+1)/10, "n": count,
                            "score": confidence, "frequency": frequency})
    # Distance is an exploratory ranking, not a calibrated uncertainty estimate.
    distance = np.abs(s - threshold)
    selective = []
    for coverage in [0.25, 0.5, 0.75, 1.0]:
        cutoff = float(np.sort(distance)[max(0, len(s)-math.ceil(len(s)*coverage))])
        mask = distance >= cutoff  # retain all ties: do not cherry-pick samples
        selective.append({"coverage": float(mask.mean()), "error": float(np.mean(p[mask] != y[mask])),
                          "n": int(mask.sum()), "margin": cutoff})
    return {"n": len(rows), "labeled": len(y), "auroc": auc,
            "fpr": fp/nreal if nreal else None, "tpr": tp/nai if nai else None,
            "accuracy": (tn+tp)/len(y),
            "balanced_accuracy": ((tn/nreal)+(tp/nai))/2 if nreal and nai else None,
            "brier": float(np.mean((s-y)**2)), "ece": float(ece),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc": roc, "reliability": reliability, "selective": selective}


def analyze(rows: list[dict], threshold: float, *, condition="clean", split="test", group=None) -> dict:
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("阈值必须在 [0,1]")
    rows = validate_rows(rows)
    selected = [r for r in rows if r["condition"] == condition and r["split"] == split
                and (not group or r["group"] == group)]
    groups = sorted({r["group"] for r in selected})
    conditions = sorted({r["condition"] for r in rows})
    by_condition = []
    for c in conditions:
        subset = [r for r in rows if r["condition"] == c and r["split"] == split
                  and (not group or r["group"] == group)]
        by_condition.append({"condition": c, **binary_metrics(subset, threshold)})
    return {"threshold": threshold, "condition": condition, "split": split,
            "metrics": binary_metrics(selected, threshold),
            "groups": [{"group": g, **binary_metrics([r for r in selected if r["group"] == g], threshold)} for g in groups],
            "conditions": by_condition, "splits": sorted({r["split"] for r in rows}),
            "errors": [r for r in selected if r["label"] is not None and (r["model_score"] > threshold) != bool(r["label"])],
            "warnings": ["ECE/Brier 是原始分数诊断，不代表输出已经校准。",
                         "阈值滑动与覆盖率曲线仅用于探索；不得用于测试集调参。",
                         "分组只有单一类别时 AUROC 不可定义；低样本量不能支持泛化结论。"]}
