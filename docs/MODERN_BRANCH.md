# Modern-Generator Branch

Status: **five-seed replication** (2026-11-24). Seed 0 is the production
artifact; the other seeds estimate split/training variance on the fixed
generator-disjoint test split.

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
- `core_train` (1,250) + `core_validation` (1,250) = 2,500 images -> label x
  family stratified 80/20 fit/calibration split (2,001 fit + 499 calibration).
- C selected by 5-fold stratified cross-validation on the fit part only.
- Probe: StandardScaler + balanced L2 logistic regression on CLIP L10 (768-d).
- Threshold: 99th percentile of calibration real scores.
- Temperature: NLL temperature scaling on the calibration split.
- Test: OpenFakeTiny `core_test` (generator-disjoint), untouched.
- External: OpenFakeTiny Reddit test, untouched.
- Replication: five seeds; each seed re-fits the split, C, threshold, and
  temperature. The test split never changes.

## Results

Five-seed mean ± sample SD across seeds:

| Evaluation | AUROC | TPR@1% FPR |
|---|---:|---:|
| OpenFakeTiny core_test | **0.9592 ± 0.0036** | **0.5836 ± 0.0339** |
| OpenFakeTiny Reddit | 0.8234 ± 0.0077 | 0.3114 ± 0.0331 |
| core_test, seen families (543 fakes) | 0.9654 ± 0.0038 | 0.6099 ± 0.0344 |
| core_test, new families (66 fakes) | 0.9084 ± 0.0068 | 0.3667 ± 0.0346 |
| WildFake test (legacy domain, seed 0 only) | 0.6550 | 0.1840 |

Seed 0, which is the production artifact, gives core_test AUROC **0.9632**
(bootstrap 95% CI 0.9547–0.9714) and TPR@1% **0.6108** (0.5090–0.6798). The
five-seed mean is the paper-level estimate; the system table uses the seed-0
artifact.

The branch is a **modern-family coverage** improvement, not a universal
detector: new-family AUROC is 0.9084, and the branch collapses on the legacy
WildFake domain (0.6550). That is why the system routes rather than replaces.

Calibration (seed 0): temperature `1.0642`, calibrated threshold `0.8865`,
calibrated ECE on core_test `0.0763`; Reddit ECE `0.2579` shows calibration does
not transfer to the external distribution.

## Secondary Synthbuster+ check

Synthbuster+ was already inspected during diagnosis, so this is a secondary
check, not an untouched benchmark. The modern branch improves the ranking from
0.6820 to **0.8085 AUROC**, with large per-generator gains on FLUX.1-dev
(0.491→0.868), Imagen 3 (0.508→0.815), SD3-medium (0.567→0.779), and SDXL
(0.832→0.903); it is mixed on DALL-E 2 and GLIDE. TPR at 1% FPR only moves
0.1135→0.1412, and the fixed threshold transfers badly (TPR 1.31%, FPR 0.00%).

The routed system sends 97.7% of Synthbuster+ to legacy, so it inherits the
legacy result rather than the better modern ranking. This is the key boundary:
a branch can improve a third domain's ranking while the router and threshold do
not transfer. See `docs/SYNTHBUSTER_SECONDARY.md`.

## Claim boundary

Safe:

- A 2,500-image, generator-disjoint modern dataset materially improves held-out
  modern-generator AUROC and TPR at 1% FPR across five seeds.
- The improvement is concentrated in families represented in training; new
  families are weaker (AUROC 0.9084, TPR@1% 0.3667).
- The branch must be routed by a domain gate; it is not a drop-in replacement
  for the legacy detector.
- On Synthbuster+, ranking improves (0.6820→0.8085), but routing and the fixed
  threshold do not transfer; the system still needs target-domain adaptation.

Not safe:

- "The modern branch solves arbitrary new generators."
- "The branch is universal or calibrated across domains."
- "The five-seed spread is a new benchmark estimate."
- "The modern branch solves Synthbuster+ or any third domain."

## Reproduce

```bash
python scripts/train_modern_branch.py
python scripts/replicate_modern_branch.py
```

Artifact: `artifacts/models/openfake_modern_clip_v1.npz`  
Reports: `experiments/system/openfake_modern_branch.json`,
`experiments/system/openfake_modern_branch_5seed.json`
