"""Frozen CLIP image features.

We deliberately expose both the projected global embedding and simple statistics
of the patch tokens, because the projected embedding is trained for image-text
alignment while the patch statistics retain more low-level information.
"""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


class CLIPFeatureExtractor:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.model_name = model_name

    @torch.no_grad()
    def extract(self, images: Iterable[Image.Image], batch_size: int = 32) -> dict:
        """Return {'global': (N, D), 'patch_mean': ..., 'patch_std': ...}."""
        globals_, means, stds = [], [], []
        buf: List[Image.Image] = []

        def flush():
            if not buf:
                return
            inputs = self.processor(images=buf, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs, output_hidden_states=True)
            g = out.image_embeds.detach().cpu().numpy()
            # last hidden state: (B, 1 + patches, D)
            h = out.hidden_states[-1].detach().cpu().numpy()
            patches = h[:, 1:, :]
            globals_.append(g)
            means.append(patches.mean(axis=1))
            stds.append(patches.std(axis=1))
            buf.clear()

        for im in images:
            buf.append(im.convert("RGB"))
            if len(buf) >= batch_size:
                flush()
        flush()

        return {
            "global": np.concatenate(globals_, axis=0),
            "patch_mean": np.concatenate(means, axis=0),
            "patch_std": np.concatenate(stds, axis=0),
        }
