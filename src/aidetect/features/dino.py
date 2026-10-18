"""Frozen DINOv2 features (CLS token + patch statistics)."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOFeatureExtractor:
    def __init__(self, model_name: str = "facebook/dinov2-small", device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.model_name = model_name

    @torch.no_grad()
    def extract(self, images: Iterable[Image.Image], batch_size: int = 32) -> dict:
        cls, means, stds = [], [], []
        buf: List[Image.Image] = []

        def flush():
            if not buf:
                return
            inputs = self.processor(images=buf, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs)
            h = out.last_hidden_state.detach().cpu().numpy()
            cls.append(h[:, 0])
            patches = h[:, 1:]
            means.append(patches.mean(1))
            stds.append(patches.std(1))
            buf.clear()

        for im in images:
            buf.append(im.convert("RGB"))
            if len(buf) >= batch_size:
                flush()
        flush()
        return {
            "dino": np.concatenate(cls, 0),
            "dino_patch_mean": np.concatenate(means, 0),
            "dino_patch_std": np.concatenate(stds, 0),
        }
