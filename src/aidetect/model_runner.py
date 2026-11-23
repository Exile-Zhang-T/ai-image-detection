"""End-to-end runner for the frozen CLIP + DINO mean-token detector."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from PIL import Image

from .inference import (
    late_fusion_score,
    load_model_bundle,
    prediction_from_score,
)


FeatureExtractor = Callable[
    [str | Path],
    tuple[np.ndarray, np.ndarray],
]


def canonicalize_for_clip(image: Image.Image) -> Image.Image:
    """Match the 128x128 Lanczos + JPEG-90 CLIP preprocessing."""
    resized = image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


class FrozenDetector:
    """Run one image through the frozen feature pipeline and probe bundle."""

    def __init__(
        self,
        bundle: Mapping[str, np.ndarray] | str | Path,
        *,
        feature_extractor: FeatureExtractor | None = None,
        device: str | None = None,
        allow_download: bool = False,
    ):
        self.bundle = dict(bundle) if isinstance(bundle, Mapping) else load_model_bundle(bundle)
        self._feature_extractor = feature_extractor
        self.device = device
        self.allow_download = allow_download
        self._clip_processor = None
        self._clip_model = None
        self._dino_processor = None
        self._dino_model = None

    def _load_models(self) -> None:
        if self._clip_model is not None:
            return
        try:
            import torch
            from transformers import (
                AutoImageProcessor,
                AutoModel,
                CLIPImageProcessor,
                CLIPVisionModelWithProjection,
            )
        except ImportError as exc:
            raise RuntimeError(
                "inference dependencies are missing; install requirements.txt"
            ) from exc
        if self.device is None:
            self.device = (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        local_only = not self.allow_download
        self._clip_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-base-patch32",
            local_files_only=local_only,
        )
        self._clip_model = (
            CLIPVisionModelWithProjection.from_pretrained(
                "openai/clip-vit-base-patch32",
                local_files_only=local_only,
            )
            .to(self.device)
            .eval()
        )
        self._dino_processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov2-small",
            local_files_only=local_only,
        )
        self._dino_model = (
            AutoModel.from_pretrained(
                "facebook/dinov2-small",
                local_files_only=local_only,
            )
            .to(self.device)
            .eval()
        )

    def _extract_features(
        self, image_path: str | Path
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._feature_extractor is not None:
            return self._feature_extractor(image_path)
        self._load_models()
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for inference") from exc
        with Image.open(image_path) as source:
            native = source.convert("RGB")
            clip_image = canonicalize_for_clip(native)
            clip_inputs = self._clip_processor(
                images=[clip_image], return_tensors="pt"
            )
            dino_inputs = self._dino_processor(
                images=[native], return_tensors="pt"
            )
            clip_inputs = {
                key: value.to(self.device) for key, value in clip_inputs.items()
            }
            dino_inputs = {
                key: value.to(self.device) for key, value in dino_inputs.items()
            }
            with torch.inference_mode():
                clip_output = self._clip_model(
                    **clip_inputs, output_hidden_states=True
                )
                dino_output = self._dino_model(**dino_inputs)
        clip_feature = clip_output.hidden_states[10][:, 0].cpu().numpy()
        dino_feature = (
            dino_output.last_hidden_state[:, 1:].mean(dim=1).cpu().numpy()
        )
        return clip_feature, dino_feature

    def extract_features(self, image_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Public feature extraction for multi-branch system consumers.

        Returns the CLIP layer-10 CLS features and the DINOv2 mean patch-token
        features, both produced with the frozen preprocessing contract.
        """
        return self._extract_features(image_path)

    def predict(self, image_path: str | Path) -> dict:
        clip_features, dino_features = self._extract_features(image_path)
        score = float(
            late_fusion_score(
                self.bundle,
                clip_features=clip_features,
                dino_features=dino_features,
            )[0]
        )
        return {
            "model_score": score,
            "threshold": float(np.asarray(self.bundle["threshold"]).reshape(())),
            "prediction": prediction_from_score(self.bundle, score),
            "calibrated_probability": None,
            "model_version": str(
                np.asarray(self.bundle["model_version"]).reshape(())
            ),
        }
