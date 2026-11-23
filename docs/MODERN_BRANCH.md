# Modern-Generator Branch

Status: **single fixed split, bootstrap CIs** (2026-11-24). Five-seed
replication is still pending.

## Why

The frozen legacy detector is trained on WildFake (2022-2023 generator
families). Independent tests exposed a modern-generator boundary:

| Test | Frozen legacy result |
|---|---:|
| CIFAKE 32x32 full test | AUROC 0.5794, TPR@1% 0.0265 |
| Synthbuster+ 2.8k test | AUROC 0.6820, TPR@1% 0.1135 |
| OpenFakeTiny core_test (2025-2026) | CLIP branch AUROC 0.8467, TPR@1% 0.3908 |

The failure is not a bug in the score; it is a data-coverage problem.

## Data and protocol

- Source: OpenFakeTiny (pinned feature cache; raw images are not redistributed).
- `core_train` (1,250) + `core_validation` (1,250) -> label x family stratified
  80/20 fit/calibration split.
- C selected by 5-fold stratified cross-validation on the fit part only.
- Probe: StandardScaler + balanced L2 logistic regression on CLIP L10 (768-d).
- Threshold: 99th percentile of calibration real scores.
- Temperature: NLL temperature scaling on the calibration split.
- Test: OpenFakeTiny `core_test` (generator-disjoint), untouched.
- External: OpenFakeTiny Reddit test, untouched.

## Results

| Evaluation | AUROC [95% CI] | TPR@1% FPR [95% CI] |
|---|---:|---:|
| OpenFakeTiny core_test | **0.9632** [0.9547, 0.9714] | **0.6108** [0.5090, 0.6798] |
| Reddit | 0.8313 [0.8058, 0.8570] | 0.3490 [0.2343, 0.4294] |
| core_test, seen families (543 fakes) | 0.9704 | 0.6354 |
| core_test, new families (66 fakes) | 0.9034 | 0.4091 |
| WildFake test (legacy domain) | 0.6550 | 0.1840 |

The branch is a **modern-family coverage** improvement, not a universal
detector: new-family AUROC is 0.9034, and the branch collapses on the legacy
WildFake domain (0.6550). That is why the system routes rather than replaces.

Calibration: temperature `1.0642`, calibrated threshold `0.8865`, calibrated
ECE on core_test `0.0763`; Reddit ECE `0.2579` shows calibration does not
transfer to the external distribution.

## Claim boundary

Safe:

- A small, generator-disjoint modern dataset materially improves held-out
  modern-generator AUROC and TPR at 1% FPR.
- The improvement is concentrated in families represented in training; new
  families are reported separately and are weaker.
- The branch must be routed by a domain gate; it is not a drop-in replacement
  for the legacy detector.

Not safe:

- "The modern branch solves arbitrary new generators."
- "The branch is universal or calibrated across domains."
- "The single-split result is a final paper-level estimate."

## Reproduce

```bash
python scripts/train_modern_branch.py
```

Artifact: `artifacts/models/openfake_modern_clip_v1.npz`
Report: `experiments/system/openfake_modern_branch.json`
