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
| Synthbuster+ secondary check | modern CLIP branch | 0.809 | `experiments/system/synthbuster_modern_eval.json` |

The CLIP backbone transfers more consistently than the fused local-token
detector. The independent StyleGAN3 result is the strongest warning against
calling the detector universal. CIFAKE and Synthbuster+ add two explicit
external failure boundaries: extreme low resolution and several recent
generators. A routed CIFAKE-trained specialist is a validated fix for the
32x32 regime after removing 378 exact train/test duplicates; it is not a
zero-shot or universal improvement.

### Secondary Synthbuster+ check (2026-11-24)

Synthbuster+ was already inspected during the earlier diagnosis, so this is a
secondary check, not an untouched benchmark. No model, threshold, or
calibration was fitted on it.

| System | AUROC | TPR@1% FPR |
|---|---:|---:|
| Frozen legacy fusion | 0.6820 | 0.1135 |
| Modern CLIP branch | **0.8085** | 0.1412 |

The modern branch improves the ranking (+0.1265 AUROC) and fixes the families it
was built for: FLUX.1-dev 0.491→0.868, Imagen 3 0.508→0.815, SD3-medium
0.567→0.779, SDXL 0.832→0.903. It is mixed or worse on DALL-E 2 (0.742→0.714)
and GLIDE (0.839→0.772).

The system does **not** capture this gain: the router sends 97.7% of
Synthbuster+ to the legacy branch, 0.2% to modern, and 2.1% to abstain;
coverage is 97.9%, fixed-threshold TPR 34.4%, FPR 10.6%, calibrated ECE 0.2265.
The modern branch's own fixed threshold also transfers badly (TPR 1.31%, FPR
0.00%). The finding is that ranking can improve on a third domain while routing
and calibration do not; target-domain routing/calibration is still required.
Evidence: `experiments/system/synthbuster_modern_eval.json`; documented in
`docs/SYNTHBUSTER_SECONDARY.md`.

## Modern-generator branch (2026-11-24)

The frozen legacy detector is trained on WildFake (2022-2023 generator
families). A separate CLIP-only branch was trained on OpenFakeTiny's
generator-disjoint core_train + core_validation rows (1,250 + 1,250), with a
label x family stratified 80/20 fit/calibration split, 5-fold C selection on
fit only, and temperature-calibrated on the calibration split. The core_test
split was untouched.

Five-seed mean ± sample SD (each seed re-fits the split, C, threshold, and
temperature; `core_test` is fixed and untouched):

| Evaluation | AUROC | TPR@1% FPR |
|---|---:|---:|
| OpenFakeTiny core_test (2025-2026 generators) | **0.9592 ± 0.0036** | **0.5836 ± 0.0339** |
| OpenFakeTiny Reddit | 0.8234 ± 0.0077 | 0.3114 ± 0.0331 |
| core_test, seen families (543 fakes) | 0.9654 ± 0.0038 | 0.6099 ± 0.0344 |
| core_test, new families (66 fakes) | 0.9084 ± 0.0068 | 0.3667 ± 0.0346 |
| WildFake test (legacy domain, seed 0) | 0.6550 | 0.1840 |

Seed 0 is the production artifact: core_test AUROC **0.9632** (bootstrap 95% CI
0.9547–0.9714), TPR@1% **0.6108** (0.5090–0.6798). The routed system table uses
this seed-0 artifact; the five-seed mean is the paper-level estimate.

The branch is a **modern-family coverage** improvement, not a universal
detector: the gain is concentrated in families represented in training, and the
branch collapses on the legacy WildFake domain. It must be routed, not used as a
drop-in replacement. Evidence:
`experiments/system/openfake_modern_branch.json` and
`experiments/system/openfake_modern_branch_5seed.json`; documented in
`docs/MODERN_BRANCH.md`.

## Routed system kernel (2026-11-24)

The kernel routes each image to the branch whose evidence covers it:

- max side <= 32 -> CIFAKE 32x32 specialist;
- router logit < -1 -> frozen legacy CLIP+DINO fusion;
- router logit > +1 -> modern CLIP branch;
- router logit in [-1, +1] -> `abstain`.

The router is a supervised legacy-vs-modern fingerprint trained on WildFake
train and OpenFakeTiny core_train, calibrated on the corresponding validation
splits, and evaluated once on the held-out test splits. Held-out evidence:

| Domain | Route | Branch AUROC | Branch TPR@1% | Coverage | TPR at threshold | FPR at threshold |
|---|---|---|---:|---:|---:|---:|
| WildFake test (legacy) | legacy 98.5% | 0.9761 | 0.6837 | 98.6% | 0.6813 | 0.82% |
| OpenFakeTiny core_test | modern 93.6% | 0.9632 | 0.6108 | 94.6% | 0.4269 | 1.03% |
| OpenFakeTiny Reddit | modern 96.6% | 0.8313 | 0.3490 | 97.0% | 0.3065 | 0.92% |
| CIFAKE 32x32 | specialist | 0.9945 | 0.9022 | 100% | 0.8983 | 0.97% |

Router held-out metrics: domain AUROC 0.9985, route accuracy 0.9746, abstain
rate 2.31%. Evidence: `experiments/system/system_eval.json`; contract and
artifacts in `docs/SYSTEM_KERNEL.md`.

The OpenFake/Reddit legacy fallback uses CLIP only because DINO mean features
are not cached for those datasets; the deployed kernel uses the full fusion.
Reddit calibrated ECE is 0.2592, so calibration is an in-domain statement, not a
cross-domain guarantee. The router is a two-domain fingerprint, not a universal
OOD detector.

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

## CLIP + DINOv2 local complementarity audit (2026-12-03)

The dual-encoder system was retained and re-evaluated under identical frozen
features and row sets. On WildFake, five-seed macro TPR at 1% FPR rises from
`0.5573 +/- 0.0283` for CLIP to `0.7411 +/- 0.0242` for a joint CLIP + DINO
mean-token probe. The paired AUROC delta is `+0.0158`, 95% family interval
`[+0.0094, +0.0242]`.

The gain is not universal. DINOv2's 29-dimensional patch statistics reach only
`0.1344 +/- 0.0199` macro TPR when used alone. Fixed 50:50 fusion is below CLIP
on OpenFake Reddit (`0.3049` vs `0.4284`), Synthbuster+ (`0.0658` vs `0.2492`),
and StyleGAN3 (`0.0042` vs `0.0228`). The score-only gate recovers four of six
TPR comparisons but has severe regressions on Synthbuster+ and StyleGAN3.

Decision: `RETAIN_DUAL_ENCODER_CONDITIONALLY`,
`USE_CLIP_FALLBACK_FOR_UNKNOWN_DOMAIN`. This preserves the CLIP + DINOv2
research contribution while keeping the measured failure boundary explicit.
See `docs/CLIP_DINO_LOCAL_AUDIT.md` and
`experiments/moe/clip_dino_external_audit.json`.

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
- A generator-disjoint modern branch trained on 2,500 OpenFakeTiny images
  (2,001 fit + 499 calibration) improves held-out 2025-2026 generator AUROC to
  0.9592 ± 0.0036 and TPR at 1% FPR to 0.5836 ± 0.0339 across five seeds; the
  gain is concentrated in families represented in training (new-family AUROC
  0.9084 ± 0.0068).
- A supervised legacy-vs-modern router separates the two evaluated domains at
  AUROC 0.9985 and enables explicit abstention (2.31% on the mixed test set).
- CLIP + DINOv2 provides stable same-domain complementarity on WildFake, while
  the local patch statistics and fixed fusion do not transfer universally to
  the six external tests.
- On a secondary Synthbuster+ check, the modern branch improves ranking from
  0.682 to 0.809 and fixes FLUX/Imagen 3/SD3 families, but the router still
  sends 97.7% to legacy and the modern fixed-threshold TPR is 1.31%; routing
  and calibration remain domain-specific.

Not safe:

- "This solves general AI-image detection."
- "The detector transfers to arbitrary GANs."
- "The score is a calibrated probability."
- "All LORSO AUROCs exceed 0.96."
- "The diffusion residual is a new primary mechanism."
- "The detector generalises to arbitrary public AI-image datasets."
- "The modern branch solves arbitrary new generators."
- "The router is a universal OOD detector or can route arbitrary new domains."
- "The routed system is already production-deployed or cross-domain calibrated."
- "The modern branch solves Synthbuster+."
- "The router generalises to a third external domain."
- "0.0992 is seed variance." It is cross-generator dispersion for seed-0 LOGO.
