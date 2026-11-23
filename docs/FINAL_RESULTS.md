# Final Results Handoff

Date: 2026-11-24

This document is the source-of-truth summary for the final paper and slides.
Do not copy numbers from historical drafts unless that number is repeated here
or appears in a file listed below.

## Frozen deployment model

- Model: `wildfake-clipdino-mean-latefusion-v1`
- CLIP branch: ViT-B/32, layer-10 CLS, 768 dimensions, canonical 128x128
  Lanczos plus JPEG quality 90.
- DINO branch: DINOv2-small, mean patch token, 384 dimensions, native RGB input.
- Fusion: mean of the two branch probabilities.
- Threshold: `0.8605600703803945`, selected from validation reals only.
- Full protocol and artifact hashes: `docs/MODEL_FREEZE.md`.

Deployment model on its in-distribution 70/15/15 held-out split:

| Metric | Value |
|---|---:|
| AUROC | 0.9761 |
| TPR at 1% FPR | 0.6837 |
| FPR at frozen threshold | 0.9398% |
| TPR at frozen threshold | 68.30% |

This is not a cross-generator result. Every generator appears in training and
test.

## Final S5/S6 ablation

WildFake 30k, group x condition 70/15/15, five seeds with an independent
train/validation/test split and refit per seed:

| System | Test AUROC | Test TPR at 1% FPR |
|---|---:|---:|
| S5: CLIP L10 + native DINO mean | 0.9768 +/- 0.0025 | 0.6760 +/- 0.0364 |
| S6: CLIP L10 + canonical DINO mean | 0.9707 +/- 0.0029 | 0.5607 +/- 0.0520 |
| S6 minus S5 | -0.0061 +/- 0.0007 | -0.1152 |

All five per-seed AUROC deltas are negative. Canonicalising the DINO branch
therefore decreases both ranking quality and the 1%-FPR operating point in this
in-distribution comparison. This is not a LOGO or cross-dataset result.

Evidence: `results/ablation_s5_s6_final.json`; checker:
`scripts/check_ablation_final.py`; figure: `paper/figures/fig_s5_s6_final.pdf`.

## Main cross-generator results

| Evaluation | Protocol | Result | Evidence |
|---|---|---:|---|
| WildFake 26-generator macro | strict LOGO, seed 0; mean +/- std across generators | 0.9346 +/- 0.0992 | `research/wildfake/results/wildfake_logo.json` |
| WildFake GAN macro | strict LOGO, seed 0; mean +/- std across GAN generators | 0.8421 +/- 0.1712 | same |
| WildFake diffusion macro | strict LOGO, seed 0; mean +/- std across diffusion generators | 0.9634 +/- 0.0254 | same |
| StyleGAN LOGO | strict LOGO, seed 0 | 0.5315 | same |
| StarGAN LOGO | strict LOGO, seed 0 | 0.6853 | same |
| WildFake CLIP+DINO mean fusion | all real | 0.951 | `research/wildfake/results/wildfake_native_vs_canon_mean.json` |
| WildFake CLIP+DINO mean fusion | matched real | 0.926 | same |
| Matched-source fusion | 5 seeds | 0.941 | `research/wildfake/results/wildfake_full_matched_controls_corrected.json` |
| Real-only source control | same matched split | 0.734 | same |

The source JSON records `protocol.seeds: 1`. The reported uncertainty is the
population standard deviation across generator AUROCs (26 all, 6 GAN, 16
diffusion), not seed-to-seed uncertainty. The matched-source protocol uses
unlabeled held-out fake features to choose the nearest real source. It is a
diagnostic control, not strict LOGO.

## External transfer

| Evaluation | Best relevant method | AUROC | Evidence |
|---|---|---:|---|
| OpenFakeTiny modern generators | CLIP+mean concat | 0.846 | `research/wildfake/results/wildfake_to_openfake.json` |
| OpenFakeTiny modern generators | CLIP | 0.823 | same |
| OpenFake Reddit | WildFake-trained CLIP | 0.599 | `research/wildfake/results/wildfake_to_openfake_with_reddit.json` |
| GenImage ADM | CLIP | 0.885 | `research/wildfake/results/wildfake_to_genimage_full.json` |
| GenImage GLIDE | CLIP | 0.872 | same |
| Independent StyleGAN3 | WildFake-trained fusion | 0.708 | `research/wildfake/results/wildfake_to_stylegan3.json` |
| CIFAKE full official test, 32x32 | CLIP only | 0.652 | `experiments/external/cifake_test.json` |
| CIFAKE full official test, 32x32 | deployment fusion | 0.579 | same |
| Synthbuster+ full official test, 13 generators | CLIP only | 0.688 | `experiments/external/synthbuster_test.json` |
| Synthbuster+ full official test, 13 generators | deployment fusion | 0.682 | same |
| CIFAKE 32x32, labels used | routed specialist fusion | 0.995 | `experiments/external/cifake_specialist.json` |

The CLIP backbone transfers more consistently than the fused local-token
detector. The independent StyleGAN3 result is the strongest warning against
calling the detector universal. CIFAKE and Synthbuster+ add two explicit
external failure boundaries: extreme low resolution and several recent
generators. A routed CIFAKE-trained specialist is a validated fix for the
32x32 regime after removing 378 exact train/test duplicates; it is not a
zero-shot or universal improvement.

## Strict real-source holdout

The old LORSO number is retracted. Corrected five-seed AUROC:

| Held-out real source | AUROC | TPR at 1% FPR |
|---|---:|---:|
| AFHQ | 0.9408 +/- 0.0056 | 0.6460 +/- 0.0315 |
| CelebA-HQ | 0.9397 +/- 0.0053 | 0.5648 +/- 0.0803 |
| Church | 0.9419 +/- 0.0082 | 0.5498 +/- 0.0575 |
| FFHQ | 0.9029 +/- 0.0107 | 0.4315 +/- 0.0572 |
| ImageNet | 0.7580 +/- 0.0172 | 0.1065 +/- 0.0637 |
| LAION-5B | 0.5794 +/- 0.0123 | 0.0228 +/- 0.0103 |

Evidence:
`research/wildfake/results/wildfake_lorso_corrected_5seed.json`.
Explanation:
`research/wildfake/docs/CORRECTIONS_2026-11-05.md`.

## Diffusion-prior residual

The public SD1.4 residual pilot is a negative result:

| Method | Macro AUROC | GAN macro |
|---|---:|---:|
| residual alone | 0.612 | 0.447 |
| CLIP+DINO patch-std baseline | 0.979 | 0.932 |
| baseline plus residual | 0.984 | 0.960 |

LOGO macro is 0.592 for residual alone. Adding it to CLIP+DINO reduces LOGO macro
from 0.947 to 0.942. It is not part of the final model.

## Paper-safe claims

Safe:

- Multi-generator coverage and CLIP+DINO fusion provide strong evidence within
  the declared WildFake strict-LOGO protocol; new external tests are weaker
  and heterogeneous.
- CLIP is the most stable external-transfer component.
- High-quality GAN faces remain a major failure boundary.
- Extreme 32x32 inputs are outside the deployed model's useful domain.
- Recent-generator transfer is heterogeneous; FLUX, Imagen 3, and SD3 cannot
  be treated as solved.
- Source/content controls explain a substantial fraction of apparent gains.
- The real-world Reddit distribution remains materially harder.

Not safe:

- "This solves general AI-image detection."
- "The detector transfers to arbitrary GANs."
- "The score is a calibrated probability."
- "All LORSO AUROCs exceed 0.96."
- "The diffusion residual is a new primary mechanism."
- "The detector generalises to arbitrary public AI-image datasets."
- "0.0992 is seed variance." It is cross-generator dispersion for seed-0 LOGO.
