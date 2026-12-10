"""Functional core of the routed AI-generated-image detector.

The system combines four frozen artifacts:

1. a legacy CLIP + DINO-mean late-fusion detector,
2. a modern-generator CLIP probe trained on OpenFakeTiny,
3. a 32x32 CIFAKE specialist,
4. a supervised legacy-vs-modern domain router.

Routing is explicit and fail-closed: inputs below 32 pixels go to the
specialist, otherwise the router selects the legacy or modern branch. Inputs
that fall inside the router's uncertainty band are abstained instead of being
forced into a branch whose evidence does not cover them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from PIL import Image

from .adaptation import TargetProfile, TargetSelector
from .inference import branch_probabilities, late_fusion_score, load_model_bundle
from .model_runner import FrozenDetector


SYSTEM_VERSION = "routed-detector-v1"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG"}


FeatureExtractor = Callable[[str | Path], tuple[np.ndarray, np.ndarray]]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def _logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(values / (1 - values))


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def _finite(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _probe_logit(
    features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: float,
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[None, :]
    if features.ndim != 2 or features.shape[1] != mean.size:
        raise ValueError(
            f"feature dimension mismatch: expected {mean.size}, got {features.shape}"
        )
    return np.clip(((features - mean) / scale) @ coef + intercept, -60.0, 60.0)


def _probe_probability(
    features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: float,
) -> np.ndarray:
    return _sigmoid(_probe_logit(features, mean, scale, coef, intercept))


@dataclass(frozen=True)
class RouteDecision:
    route: str
    domain_logit: float
    low_logit: float
    high_logit: float


class DomainRouter:
    """Supervised legacy-vs-modern domain fingerprint."""

    REQUIRED = frozenset(
        {
            "mean",
            "scale",
            "coef",
            "intercept",
            "low_logit",
            "high_logit",
            "model_version",
        }
    )

    def __init__(self, bundle: Mapping[str, np.ndarray]):
        missing = self.REQUIRED.difference(bundle)
        if missing:
            raise ValueError(f"router bundle missing fields: {sorted(missing)}")
        self.mean = _finite("router_mean", bundle["mean"]).reshape(-1)
        self.scale = _finite("router_scale", bundle["scale"]).reshape(-1)
        self.coef = _finite("router_coef", bundle["coef"]).reshape(-1)
        if not (self.mean.shape == self.scale.shape == self.coef.shape):
            raise ValueError("router scaler/probe dimensions differ")
        if np.any(self.scale == 0):
            raise ValueError("router scaler contains a zero scale")
        self.intercept = float(np.asarray(bundle["intercept"]).reshape(()))
        if not np.isfinite(self.intercept):
            raise ValueError("router intercept is not finite")
        self.low_logit = float(np.asarray(bundle["low_logit"]).reshape(()))
        self.high_logit = float(np.asarray(bundle["high_logit"]).reshape(()))
        if not np.isfinite([self.low_logit, self.high_logit]).all():
            raise ValueError("router thresholds are not finite")
        if not self.low_logit < self.high_logit:
            raise ValueError("router low_logit must be below high_logit")
        self.model_version = str(np.asarray(bundle["model_version"]).reshape(()))
        self.temperature = float(
            np.asarray(bundle.get("temperature", np.asarray(1.0))).reshape(())
        )
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("router temperature must be positive and finite")

    @classmethod
    def load(cls, path: str | Path) -> "DomainRouter":
        return cls(_load_npz(path))

    def logits(self, clip_features: np.ndarray) -> np.ndarray:
        return _probe_logit(
            clip_features, self.mean, self.scale, self.coef, self.intercept
        )

    def route(self, clip_features: np.ndarray) -> RouteDecision:
        logit = float(self.logits(clip_features).reshape(-1)[0])
        if logit < self.low_logit:
            route = "legacy"
        elif logit > self.high_logit:
            route = "modern"
        else:
            route = "unknown"
        return RouteDecision(
            route=route,
            domain_logit=logit,
            low_logit=self.low_logit,
            high_logit=self.high_logit,
        )

    def probability_modern(self, clip_features: np.ndarray) -> float:
        logit = float(self.logits(clip_features).reshape(-1)[0])
        return float(_sigmoid(np.asarray(logit / self.temperature)))


class ModernProbe:
    """CLIP-only modern-generator probe with temperature calibration."""

    REQUIRED = frozenset(
        {
            "mean",
            "scale",
            "coef",
            "intercept",
            "threshold",
            "temperature",
            "calibrated_threshold",
            "model_version",
        }
    )

    def __init__(self, bundle: Mapping[str, np.ndarray]):
        missing = self.REQUIRED.difference(bundle)
        if missing:
            raise ValueError(f"modern bundle missing fields: {sorted(missing)}")
        self.mean = _finite("modern_mean", bundle["mean"]).reshape(-1)
        self.scale = _finite("modern_scale", bundle["scale"]).reshape(-1)
        self.coef = _finite("modern_coef", bundle["coef"]).reshape(-1)
        if not (self.mean.shape == self.scale.shape == self.coef.shape):
            raise ValueError("modern scaler/probe dimensions differ")
        if np.any(self.scale == 0):
            raise ValueError("modern scaler contains a zero scale")
        self.intercept = float(np.asarray(bundle["intercept"]).reshape(()))
        self.threshold = float(np.asarray(bundle["threshold"]).reshape(()))
        self.temperature = float(np.asarray(bundle["temperature"]).reshape(()))
        self.calibrated_threshold = float(
            np.asarray(bundle["calibrated_threshold"]).reshape(())
        )
        self.model_version = str(np.asarray(bundle["model_version"]).reshape(()))
        if not all(
            np.isfinite(value)
            for value in (
                self.intercept,
                self.threshold,
                self.temperature,
                self.calibrated_threshold,
            )
        ):
            raise ValueError("modern bundle contains non-finite values")
        if self.temperature <= 0:
            raise ValueError("modern temperature must be positive")

    @classmethod
    def load(cls, path: str | Path) -> "ModernProbe":
        return cls(_load_npz(path))

    def raw_score(self, clip_features: np.ndarray) -> float:
        return float(
            _probe_probability(
                clip_features,
                self.mean,
                self.scale,
                self.coef,
                self.intercept,
            ).reshape(-1)[0]
        )

    def calibrated_probability(self, clip_features: np.ndarray) -> float:
        score = self.raw_score(clip_features)
        return float(_sigmoid(np.asarray(_logit(np.asarray(score)) / self.temperature)))


class LegacyCalibration:
    """Temperature calibration for the frozen legacy fusion score."""

    REQUIRED = frozenset({"temperature", "threshold_raw", "threshold_calibrated"})

    def __init__(self, bundle: Mapping[str, np.ndarray]):
        missing = self.REQUIRED.difference(bundle)
        if missing:
            raise ValueError(f"legacy calibration missing fields: {sorted(missing)}")
        self.temperature = float(np.asarray(bundle["temperature"]).reshape(()))
        self.threshold_raw = float(np.asarray(bundle["threshold_raw"]).reshape(()))
        self.threshold_calibrated = float(
            np.asarray(bundle["threshold_calibrated"]).reshape(())
        )
        if self.temperature <= 0 or not all(
            np.isfinite(value)
            for value in (
                self.temperature,
                self.threshold_raw,
                self.threshold_calibrated,
            )
        ):
            raise ValueError("legacy calibration contains invalid values")

    @classmethod
    def load(cls, path: str | Path) -> "LegacyCalibration":
        return cls(_load_npz(path))

    def calibrated_probability(self, raw_score: float) -> float:
        return float(
            _sigmoid(np.asarray(_logit(np.asarray(float(raw_score))) / self.temperature))
        )


def binary_decision(score: float, threshold: float) -> str:
    """Strict greater-than rule used by every branch."""
    if not np.isfinite(score) or not np.isfinite(threshold):
        raise ValueError("score and threshold must be finite")
    return "ai" if float(score) > float(threshold) else "real"


class SystemDetector:
    """Route one image to the branch whose domain evidence covers it."""

    def __init__(
        self,
        legacy_bundle: Mapping[str, np.ndarray] | str | Path,
        modern_bundle: Mapping[str, np.ndarray] | str | Path,
        specialist_bundle: Mapping[str, np.ndarray] | str | Path,
        router_bundle: Mapping[str, np.ndarray] | str | Path,
        legacy_calibration: Mapping[str, np.ndarray] | str | Path,
        *,
        feature_extractor: FeatureExtractor | None = None,
        device: str | None = None,
        allow_download: bool = False,
        abstain_margin: float = 0.0,
        target_selector: TargetSelector | None = None,
        registered_target_profile: TargetProfile | None = None,
    ):
        self.legacy_bundle = (
            dict(legacy_bundle)
            if isinstance(legacy_bundle, Mapping)
            else load_model_bundle(legacy_bundle)
        )
        self.specialist_bundle = (
            dict(specialist_bundle)
            if isinstance(specialist_bundle, Mapping)
            else load_model_bundle(specialist_bundle)
        )
        self.modern = (
            ModernProbe(modern_bundle)
            if isinstance(modern_bundle, Mapping)
            else ModernProbe.load(modern_bundle)
        )
        self.router = (
            DomainRouter(router_bundle)
            if isinstance(router_bundle, Mapping)
            else DomainRouter.load(router_bundle)
        )
        self.legacy_calibration = (
            LegacyCalibration(legacy_calibration)
            if isinstance(legacy_calibration, Mapping)
            else LegacyCalibration.load(legacy_calibration)
        )
        if not 0.0 <= abstain_margin < 0.5:
            raise ValueError("abstain_margin must be in [0, 0.5)")
        self.abstain_margin = float(abstain_margin)
        if (target_selector is None) != (registered_target_profile is None):
            raise ValueError(
                "target_selector and registered_target_profile must be supplied together"
            )
        self.target_selector = target_selector
        self.registered_target_profile = registered_target_profile
        self._feature_detector = FrozenDetector(
            self.legacy_bundle,
            feature_extractor=feature_extractor,
            device=device,
            allow_download=allow_download,
        )

    def _validate_image(self, image_path: str | Path) -> tuple[int, int, str]:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("image must be JPEG or PNG")
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("image exceeds the 12 MB limit")
        try:
            with Image.open(path) as image:
                if image.format not in SUPPORTED_FORMATS:
                    raise ValueError("image contents must be JPEG or PNG")
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise ValueError("image dimensions must be positive")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("image exceeds the 16 MP limit")
                return width, height, str(image.format)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"cannot read image: {path}") from exc

    def _target_branch_scores(
        self,
        clip_features: np.ndarray,
        dino_features: np.ndarray,
        legacy_score: float,
        modern_score: float,
    ) -> dict[str, float]:
        p_clip, _ = branch_probabilities(
            self.legacy_bundle,
            clip_features=clip_features,
            dino_features=dino_features,
        )
        return {
            "legacy_fusion": legacy_score,
            "legacy_clip": float(p_clip[0]),
            "modern_clip": modern_score,
        }

    def predict(
        self,
        image_path: str | Path,
        *,
        target_profile: TargetProfile | None = None,
    ) -> dict:
        width, height, image_format = self._validate_image(image_path)
        clip_features, dino_features = self._feature_detector.extract_features(image_path)
        return self.predict_features(
            clip_features,
            dino_features,
            width=width,
            height=height,
            image_format=image_format,
            target_profile=target_profile,
        )

    def predict_features(
        self,
        clip_features: np.ndarray,
        dino_features: np.ndarray,
        *,
        width: int,
        height: int,
        image_format: str = "unknown",
        target_profile: TargetProfile | None = None,
    ) -> dict:
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        clip_features = np.asarray(clip_features, dtype=np.float64)
        dino_features = np.asarray(dino_features, dtype=np.float64)
        if clip_features.ndim == 1:
            clip_features = clip_features[None, :]
        if dino_features.ndim == 1:
            dino_features = dino_features[None, :]
        if clip_features.shape[0] != 1 or dino_features.shape[0] != 1:
            raise ValueError("system inference expects exactly one image")

        max_side = max(int(width), int(height))
        legacy_score = float(
            late_fusion_score(
                self.legacy_bundle,
                clip_features=clip_features,
                dino_features=dino_features,
            )[0]
        )
        modern_score = self.modern.raw_score(clip_features)
        branch_scores = {"legacy": legacy_score, "modern": modern_score}
        common = {
            "schema_version": 1,
            "system_version": SYSTEM_VERSION,
            "input": {
                "width": int(width),
                "height": int(height),
                "max_side": max_side,
                "format": image_format,
            },
            "branch_versions": {
                "legacy": str(
                    np.asarray(self.legacy_bundle["model_version"]).reshape(())
                ),
                "modern": self.modern.model_version,
                "specialist": str(
                    np.asarray(self.specialist_bundle["model_version"]).reshape(())
                ),
                "router": self.router.model_version,
            },
        }
        if self.target_selector is not None:
            common["selector_probability"] = self.target_selector.target_probability(
                clip_features
            )
            common["branch_versions"]["target_selector"] = (
                self.target_selector.selector_version
            )
            common["target_selector"] = self.target_selector.to_dict()

        profile = target_profile
        route_reason = "declared_target_profile"
        if profile is None and self.target_selector is not None:
            choice = self.target_selector.choose(clip_features)
            if choice == "target":
                profile = self.registered_target_profile
                route_reason = "selector_target"
            elif choice == "uncertain":
                target_scores = self._target_branch_scores(
                    clip_features, dino_features, legacy_score, modern_score
                )
                return {
                    **common,
                    "route": "target_uncertain",
                    "domain": "unknown",
                    "route_reason": "selector_uncertain",
                    "domain_logit": None,
                    "domain_probability_modern": None,
                    "model_score": None,
                    "calibrated_probability": None,
                    "threshold": None,
                    "calibrated_threshold": None,
                    "calibration": None,
                    "decision": "abstain",
                    "abstain_reason": "target_domain_uncertain",
                    "branch_scores": target_scores,
                    "target_profile": (
                        self.registered_target_profile.to_dict()
                        if self.registered_target_profile is not None
                        else None
                    ),
                }

        if profile is not None:
            target_scores = self._target_branch_scores(
                clip_features, dino_features, legacy_score, modern_score
            )
            if profile.branch not in target_scores:
                raise ValueError(
                    f"target profile branch {profile.branch!r} is not a candidate"
                )
            raw_score = float(target_scores[profile.branch])
            applied = profile.apply(raw_score)
            return {
                **common,
                "route": "target_profile",
                "domain": profile.domain,
                "route_reason": route_reason,
                "domain_logit": None,
                "domain_probability_modern": None,
                "model_score": raw_score,
                "calibrated_probability": applied["calibrated_probability"],
                "threshold": applied["threshold"],
                "calibrated_threshold": applied["calibrated_threshold"],
                "calibration": "platt",
                "decision": applied["decision"],
                "abstain_reason": None,
                "branch_scores": target_scores,
                "target_profile": profile.to_dict(),
            }

        if max_side <= 32:
            specialist_score = float(
                late_fusion_score(
                    self.specialist_bundle,
                    clip_features=clip_features,
                    dino_features=dino_features,
                )[0]
            )
            specialist_threshold = float(
                np.asarray(self.specialist_bundle["threshold"]).reshape(())
            )
            specialist_temperature = None
            if "temperature" in self.specialist_bundle:
                specialist_temperature = float(
                    np.asarray(self.specialist_bundle["temperature"]).reshape(())
                )
                if not np.isfinite(specialist_temperature) or specialist_temperature <= 0:
                    raise ValueError("specialist temperature must be positive and finite")
            if specialist_temperature is None:
                calibrated_probability = None
                calibrated_threshold = None
                calibration_name = "unavailable"
            else:
                calibrated_probability = float(
                    _sigmoid(_logit(np.asarray(specialist_score)) / specialist_temperature)
                )
                calibrated_threshold = float(
                    _sigmoid(_logit(np.asarray(specialist_threshold)) / specialist_temperature)
                )
                calibration_name = "temperature"
            branch_scores["specialist"] = specialist_score
            return {
                **common,
                "route": "low_res_specialist",
                "domain": "low_res_32",
                "route_reason": "max_side<=32",
                "domain_logit": None,
                "domain_probability_modern": None,
                "model_score": specialist_score,
                "calibrated_probability": calibrated_probability,
                "threshold": specialist_threshold,
                "calibrated_threshold": calibrated_threshold,
                "calibration": calibration_name,
                "decision": binary_decision(specialist_score, specialist_threshold),
                "abstain_reason": None,
                "branch_scores": branch_scores,
            }

        routing = self.router.route(clip_features)
        domain_probability = self.router.probability_modern(clip_features)
        if routing.route == "unknown":
            return {
                **common,
                "route": "unknown",
                "domain": "unknown",
                "route_reason": "router_uncertain",
                "domain_logit": routing.domain_logit,
                "domain_probability_modern": domain_probability,
                "model_score": None,
                "calibrated_probability": None,
                "threshold": None,
                "calibrated_threshold": None,
                "calibration": None,
                "decision": "abstain",
                "abstain_reason": "unknown_domain",
                "branch_scores": branch_scores,
            }

        if routing.route == "legacy":
            raw_threshold = float(np.asarray(self.legacy_bundle["threshold"]).reshape(()))
            calibrated_threshold = self.legacy_calibration.threshold_calibrated
            calibrated_probability = self.legacy_calibration.calibrated_probability(
                legacy_score
            )
            model_score = legacy_score
            threshold = raw_threshold
            calibration_name = "temperature"
            route = "legacy"
            domain = "legacy"
        else:
            raw_threshold = self.modern.threshold
            calibrated_threshold = self.modern.calibrated_threshold
            calibrated_probability = self.modern.calibrated_probability(clip_features)
            model_score = modern_score
            threshold = raw_threshold
            calibration_name = "temperature"
            route = "modern"
            domain = "modern"

        decision = binary_decision(model_score, threshold)
        abstain_reason = None
        if self.abstain_margin > 0:
            confidence = max(calibrated_probability, 1.0 - calibrated_probability)
            if confidence < 0.5 + self.abstain_margin:
                decision = "abstain"
                abstain_reason = "low_confidence"

        return {
            **common,
            "route": route,
            "domain": domain,
            "route_reason": "router_legacy" if route == "legacy" else "router_modern",
            "domain_logit": routing.domain_logit,
            "domain_probability_modern": domain_probability,
            "model_score": model_score,
            "calibrated_probability": calibrated_probability,
            "threshold": threshold,
            "calibrated_threshold": calibrated_threshold,
            "calibration": calibration_name,
            "decision": decision,
            "abstain_reason": abstain_reason,
            "branch_scores": branch_scores,
        }
