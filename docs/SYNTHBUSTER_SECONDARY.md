# Secondary Synthbuster+ Check

Status: **secondary external check** (2026-11-24). Synthbuster+ was already
inspected during the earlier negative-transfer diagnosis, so this is not an
untouched benchmark. No model, threshold, or calibration was fitted on it.

## Data

- Source: `marco-willi/synthbuster-plus`, pinned revision
  `dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5`.
- Official test split: 2,800 rows, 200 real (Raise1K) and 2,600 fake, 13
  generators x 200.
- Features: CLIP L10 (canonical 128/Lanczos/JPEG-90) + DINOv2-small mean patch
  token (native RGB), same contract as the legacy detector.
- Raw snapshot was removed after feature extraction; the 11 MB feature cache is
  local under `data/external/synthbuster_features.npz` and is git-ignored.

## Results

| System | AUROC | TPR@1% FPR |
|---|---:|---:|
| Frozen legacy fusion | 0.6820 | 0.1135 |
| Frozen legacy CLIP branch | 0.6877 | 0.1765 |
| **Modern CLIP branch** | **0.8085** | **0.1412** |

Modern-branch bootstrap 95% CI: AUROC 0.782–0.837, TPR@1% 0.120–0.397.
The ranking improves by **+0.1265 AUROC**, but the TPR at 1% FPR only moves
from 0.1135 to 0.1412. The fixed modern threshold transfers badly: TPR 1.31%,
FPR 0.00% (the threshold is calibrated on OpenFake, not Synthbuster).

Per-generator highlights:

| Generator | Legacy fusion AUROC | Modern AUROC |
|---|---:|---:|
| FLUX.1-dev | 0.491 | **0.868** |
| Imagen 3 | 0.508 | **0.815** |
| SD3-medium | 0.567 | **0.779** |
| Stable Diffusion 2 | 0.775 | 0.797 |
| Stable Diffusion XL | 0.832 | **0.903** |
| DALL-E 2 | 0.742 | 0.714 |
| GLIDE | 0.839 | 0.772 |

The modern branch fixes the families it was built for (FLUX, Imagen, SD3,
SD1.x/2/XL) but is mixed or worse on some older families (DALL-E 2, GLIDE).

## What happens in the routed system

The router sends **97.7%** of Synthbuster+ to the legacy branch, 0.2% to the
modern branch, and 2.1% to abstain. The system therefore inherits the legacy
result, not the better modern ranking:

| System metric | Value |
|---|---:|
| Coverage | 97.9% |
| Abstain rate | 2.1% |
| TPR at fixed threshold (covered) | 34.4% |
| FPR at fixed threshold (covered) | 10.6% |
| Calibrated ECE (covered) | 0.2265 |

This is the key system finding: **the modern branch can rank a third domain
better, but the router and threshold do not transfer to it.** The router is a
two-domain fingerprint, not a universal OOD detector.

## Claim boundary

Safe:

- The modern branch improves Synthbuster+ ranking from 0.682 to 0.809 and
  substantially improves FLUX, Imagen 3, SD3, and SDXL.
- The router and the fixed threshold do not transfer to this third domain:
  97.7% is routed legacy, and the modern fixed-threshold TPR is 1.3%.
- Target-domain routing and calibration are still required before deployment.

Not safe:

- "The modern branch solves Synthbuster+."
- "The router generalises to arbitrary new domains."
- "A better AUROC is enough for a deployable decision."

## Reproduce

```bash
python scripts/evaluate_synthbuster_modern.py \
  --data-dir data/external/synthbuster_plus/data \
  --features data/external/synthbuster_features.npz
```

Report: `experiments/system/synthbuster_modern_eval.json`.
