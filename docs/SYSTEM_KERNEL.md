# Routed Detector System Kernel

Status: **functional kernel v1** (2026-11-24). This is the core routing,
calibration, and decision layer, not a deployed HTTP service.

The single frozen detector is credible only inside its declared legacy domain.
External tests showed two hard boundaries: 32x32 inputs and modern
(2025-2026) generators. This kernel turns those boundaries into explicit
system behaviour:

- a 32x32 specialist for the low-resolution regime;
- a modern-generator branch trained on generator-disjoint OpenFakeTiny data;
- a supervised legacy-vs-modern domain router;
- calibrated probabilities where calibration evidence exists;
- `abstain` for inputs that fall inside the router's uncertainty band.

## Architecture

```text
JPEG/PNG
  -> input validation (format, size, pixels)
  -> feature extraction (CLIP L10 + DINOv2 mean patch token)
  -> max_side <= 32 ? 32x32 specialist
     else domain router (CLIP L10 logit)
          legacy  -> CLIP + DINO-mean late fusion
          modern  -> OpenFakeTiny CLIP probe
          unknown -> abstain
  -> temperature calibration
  -> decision: ai / real / abstain
```

The route is fail-closed. A missing or invalid artifact is an error; there is no
silent fallback to a branch whose evidence does not cover the input.

## Artifacts

| Artifact | Version | SHA-256 |
|---|---|---|
| `artifacts/models/clipdino_mean_latefusion_v1.npz` | `wildfake-clipdino-mean-latefusion-v1` | `2cfa3e8d43973894c98db27b1361f2d4292b626b33f4ab4cd5164a4b40272a86` |
| `artifacts/models/cifake32_clipdino_specialist_v1.npz` | `cifake32-clipdino-specialist-v1` | `43c625bd6e3873b39ae6cc1b3d1bea59cbd43b4a543fb8094e2e1cbca71d6ac2` |
| `artifacts/models/openfake_modern_clip_v1.npz` | `openfake-modern-clip-v1` | `95093a32e507d6cbf497bc8eeb8ebde5fbd8e2f6a9848bb987015da9be09d366` |
| `artifacts/models/domain_router_legacy_vs_modern_v1.npz` | `domain-router-legacy-vs-modern-v1` | `09a21303fb90573e2e85a10b7aa1edc521ddc892f87a725bed7b1ae1dd65cf0d` |
| `artifacts/models/legacy_calibration_v1.npz` | `legacy-calibration-v1` | `cbf0037933a23cff01e6410ec8e58e671b596ffe0bf75ec20f3cbfd5c740df9d` |

The legacy and specialist bundles were already tracked. The modern branch,
router, and legacy calibration are new in this kernel. Each has a producer
script and a JSON report under `experiments/system/`.

## Routing rules

| Condition | Route | Branch |
|---|---|---|
| `max(width, height) <= 32` | `low_res_specialist` | CIFAKE 32x32 CLIP+DINO specialist |
| router logit `< -1.0` | `legacy` | frozen CLIP+DINO late fusion |
| router logit `> 1.0` | `modern` | OpenFakeTiny CLIP probe |
| `-1.0 <= logit <= 1.0` | `unknown` | `abstain` (`unknown_domain`) |

The router is a **supervised domain fingerprint**, not a universal OOD
detector. It was trained on the WildFake train split (legacy) and the
OpenFakeTiny core_train split (modern), calibrated on the corresponding
validation splits, and evaluated once on the held-out WildFake test and
OpenFake core_test splits. The `+/-1` logit band is fixed before test; it is not
selected on test.

## Target profiles and auto mode (optional)

A deployment can register a target domain with a `TargetProfile` JSON
(`experiments/system/target_profiles/`). The profile selects a candidate branch,
fits Platt calibration on the labelled target sample, and sets a raw threshold
at the requested target FPR. It is applied only when the caller declares the
target domain via `--target-profile`; a declared profile bypasses the router and
the low-resolution route.

Auto mode additionally registers a `TargetSelector` artifact
(`selector_synthbuster_v1.npz`, version `target-selector-v1`):

| Selector target probability | Route | Behaviour |
|---|---|---|
| `>= 0.9` | `target_profile` | apply the registered profile |
| `0.5 <= p < 0.9` | `target_uncertain` | `abstain` (`target_domain_uncertain`) |
| `< 0.5` | normal router | legacy / modern / unknown |

Auto mode is **opt-in**: it needs both `--target-selector` and
`--registered-target-profile`. It is supervised registered-domain selection, not
open-set OOD. On the Synthbuster+ probe, target match is 63.7% at 0.9 with 1.3%
WildFake false target; at 0.5 it is 83.3% with 4.5% false. The 1% target-FPR
profile is unreliable with 100 target reals; 5% is the practical operating point.

## Decision contract

`scripts/predict_system.py` returns JSON with:

```json
{
  "schema_version": 1,
  "system_version": "routed-detector-v1",
  "route": "legacy | modern | low_res_specialist | unknown",
  "domain": "legacy | modern | low_res_32 | unknown",
  "route_reason": "router_legacy | router_modern | router_uncertain | max_side<=32",
  "domain_logit": -5.19,
  "domain_probability_modern": 0.00007,
  "model_score": 0.6502,
  "calibrated_probability": 0.7159,
  "threshold": 0.8605600703803945,
  "calibrated_threshold": 0.9377747767771173,
  "calibration": "temperature | unavailable | null",
  "decision": "ai | real | abstain",
  "abstain_reason": null,
  "branch_scores": {"legacy": 0.6502, "modern": 0.0015},
  "branch_versions": {"legacy": "...", "modern": "...", "specialist": "...", "router": "..."},
  "input": {"width": 256, "height": 256, "max_side": 256, "format": "PNG"}
}
```

`model_score` remains a model score. `calibrated_probability` is a
temperature-calibrated probability only when the branch has a calibration
artifact; the 32x32 specialist returns `null` and `calibration="unavailable"`.

## Evidence

Held-out evaluation on cached features (`experiments/system/system_eval.json`):

| Domain | Route | Branch AUROC | Branch TPR@1% FPR | Coverage | TPR at threshold | FPR at threshold | ECE (calibrated) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| WildFake test (legacy) | legacy 98.5% | 0.9761 | 0.6837 | 98.6% | 0.6813 | 0.82% | 0.0295 |
| OpenFakeTiny core_test (2025-26) | modern 93.6% | 0.9632 | 0.6108 | 94.6% | 0.4269 | 1.03% | 0.0723 |
| OpenFakeTiny Reddit | modern 96.6% | 0.8313 | 0.3490 | 97.0% | 0.3065 | 0.92% | 0.2592 |
| CIFAKE 32x32 (from specialist report) | specialist 100% | 0.9945 | 0.9022 | 100% | 0.8983 | 0.97% | n/a |

The modern-branch row uses the seed-0 production artifact. Five-seed
replication (each seed re-fits the split, C, threshold, and temperature) gives
**0.9592 ± 0.0036 AUROC** and **0.5836 ± 0.0339 TPR@1% FPR** on core_test;
evidence is `experiments/system/openfake_modern_branch_5seed.json`.

Router held-out metrics:

| Metric | Value |
|---|---:|
| Domain AUROC (WildFake test vs OpenFake core_test) | 0.9985 |
| Route accuracy (correct branch or abstain) | 0.9746 |
| Abstain rate | 2.31% |
| WildFake test -> legacy | 98.54% |
| OpenFake core_test -> modern | 93.60% |

The TPR at the fixed threshold is lower than TPR at the oracle 1% FPR point on
OpenFake. The threshold is calibrated on a separate calibration split and
transferred; this operating-point gap is reported rather than hidden.

## What is production-shaped here

- **Fail closed:** unknown route -> `abstain`, not a guessed branch.
- **Versioned artifacts:** every score carries branch versions.
- **Provenance:** each new artifact has a producer script, a JSON report, and a
  SHA-256 in `docs/SYSTEM_KERNEL.md`.
- **No test tuning:** branch/router thresholds and temperatures are selected on
  train/validation/calibration splits; test is used once.
- **Tests:** `tests/test_system_*.py` cover routing, thresholds, calibration,
  the decision contract, input validation, and the artifact contract.
- **Explicit calibration semantics:** `calibrated_probability` is null when no
  calibration artifact exists.

## Limitations / next gates

- The router is a two-domain fingerprint. A genuinely new domain can be
  misrouted; only the `+/-1` logit band abstains.
- The modern branch is replicated over five seeds; the production artifact is
  seed 0. The five-seed mean is 0.9592 ± 0.0036 AUROC and 0.5836 ± 0.0339 TPR
  at 1% FPR on core_test.
- The modern branch gains are concentrated in generator families represented
  in its training data: five-seed new-family AUROC is 0.9084 ± 0.0068 versus
  0.9654 ± 0.0038 on seen families.
- Reddit calibration does not transfer (ECE 0.2592); calibration is an
  in-domain statement, not a cross-domain guarantee.
- On a secondary Synthbuster+ check, the router sends 97.7% to legacy even
  though the modern branch ranks better (0.6820→0.8085 AUROC); the domain
  fingerprint and fixed threshold do not transfer to a third domain. See
  `docs/SYNTHBUSTER_SECONDARY.md`.
- The 32x32 specialist has no temperature calibration and is evaluated on one
  fixed split.
- No HTTP service, authentication, rate limiting, persistence, drift monitor, or
  human-review queue yet. Those are deployment work, not kernel work.

## Reproduce

```bash
python scripts/train_modern_branch.py
python scripts/train_domain_router.py
python scripts/fit_legacy_calibration.py
python scripts/evaluate_system.py
python scripts/predict_system.py tests/fixtures/real_imagenet_sample.png
```

The scripts default to the local OpenFakeTiny/WildFake feature caches under
`~/HKUST/HKUST-CV/Uncharted/kaggle_outputs/`; override the paths with the
corresponding `--openfake` / `--wildfake` arguments.
