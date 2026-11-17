# WildFake 30k Research Handoff

Data ID: `research-handoff-wildfake-30k`

Handoff date: 2026-11-05

## Purpose

This handoff makes the November 2 research results reviewable from the main
course repository without committing large feature caches or relying on a
private local workspace.

The selected research implementation is under `research/wildfake/`:

- `scripts/`: all 118 evaluation and extraction scripts from the exploration;
- `results/`: result JSON files through the 2026-11-05 corrections;
- `kaggle_notebooks/`: the exact Kaggle extraction and diffusion-pilot code;
- `docs/`: the exploration state, log, findings, data protocol, synthesis, and
  mechanism registry.

Large NPZ caches are intentionally not committed. They are available to
authorized project members in the private Kaggle dataset:

<https://www.kaggle.com/datasets/exile86/uncharted-wildfake-30k-feature-handoff>

Their sizes and checksums are recorded in
`artifacts/manifests/wildfake-30k.json`. The frozen inference bundle is
committed separately under `artifacts/models/`.

Download the private cache after Kaggle access has been granted:

```bash
kaggle datasets download \
  -d exile86/uncharted-wildfake-30k-feature-handoff \
  -p kaggle_outputs --unzip
```

## Relevant result files

| Topic | File |
|---|---|
| 26-generator LOGO | `research/wildfake/results/wildfake_logo.json` |
| corrected patch replay | `research/wildfake/results/wildfake_patch_full_multiseed_corrected.json` |
| matched-source controls | `research/wildfake/results/wildfake_full_matched_controls_corrected.json` |
| native vs canonical mean | `research/wildfake/results/wildfake_native_vs_canon_mean.json` |
| low-token full replay | `research/wildfake/results/wildfake_lowtoken_full.json` |
| GenImage transfer | `research/wildfake/results/wildfake_to_genimage_full.json` |
| OpenFake/Reddit transfer | `research/wildfake/results/wildfake_to_openfake_with_reddit.json` |
| StyleGAN3 transfer | `research/wildfake/results/wildfake_to_stylegan3.json` |
| spectral negative result | `research/wildfake/results/wildfake_spectral_eval.json` |
| diffusion-prior residual | `research/wildfake/results/wildfake_diffusion_eval.json` |
| corrected strict LORSO, 5 seeds | `research/wildfake/results/wildfake_lorso_corrected_5seed.json` |

## Feature-cache verification

```bash
shasum -a 256 \
  wildfake_features.npz \
  wildfake_patch_features_corrected.npz \
  wildfake_dino_canon_mean.npz
```

Expected checksums:

```text
e77d55a50a8308f1bf6c469c2f608c96da27a7c6110000154243fda354831089  wildfake_features.npz
6946d17ea99b8a7218a54fa64ea41e260db480abd76d68663fb0d029811f15e7  wildfake_patch_features_corrected.npz
0460137a2d0e4e204f42acc022d82de82fd7eac02594c63c702ef58b3e87cb48  wildfake_dino_canon_mean.npz
```

## Data protocols

Two protocols are intentionally kept separate:

1. Repository GenImage studies use 50/15/35 and seeds 0-4.
2. WildFake 30k studies use 70/15/15, stratified by `group x condition`, with
   seeds 0-4.

Never compare numbers across these protocols without an explicit label.

## Main conclusion to preserve

The evidence supports a bounded result:

- multi-generator coverage and CLIP+DINO fusion improve many unseen-diffusion
  cases;
- high-quality GAN faces remain difficult;
- source/content controls explain a material part of several apparent gains;
- the independent StyleGAN3 and Reddit results prohibit a claim that the general
  problem is solved.

The final model freeze is in `docs/MODEL_FREEZE.md`.

## Diffusion-prior residual verdict

The SD1.4 UNet residual pilot contains 980 selected WildFake samples and four
timesteps: 100, 300, 500 and 700. Its corrected group-stratified evaluation gives:

| Method | Pooled AUROC | Macro AUROC | GAN macro | Diffusion macro |
|---|---:|---:|---:|---:|
| residual, all 22 features | 0.593 | 0.612 | 0.447 | 0.703 |
| residual, MSE columns | 0.563 | 0.576 | 0.432 | 0.647 |
| residual, profile columns | 0.536 | 0.549 | 0.401 | 0.618 |
| CLIP + DINO patch-std baseline | 0.965 | 0.979 | 0.932 | 0.992 |
| CLIP+DINO plus residual | 0.976 | 0.984 | 0.960 | 0.990 |

Leave-one-generator-out residual macro is 0.592 (GAN 0.416, diffusion 0.688).
The CLIP+DINO patch-std baseline reaches LOGO macro 0.947; adding the residual
reduces it to 0.942. The residual is a weak standalone cue with no reliable
incremental benefit, so it is not accepted as a new primary mechanism.

## LORSO correction

The earlier `wildfake_lorso.json` is **superseded**. Its mask accidentally
included the named held-out real source in training and validation. The corrected
strict protocol excludes that source everywhere except test:

| Held-out real source | AUROC, mean +/- std | TPR at 1% FPR |
|---|---:|---:|
| AFHQ | 0.9408 +/- 0.0056 | 0.6460 +/- 0.0315 |
| CelebA-HQ | 0.9397 +/- 0.0053 | 0.5648 +/- 0.0803 |
| Church | 0.9419 +/- 0.0082 | 0.5498 +/- 0.0575 |
| FFHQ | 0.9029 +/- 0.0107 | 0.4315 +/- 0.0572 |
| ImageNet | 0.7580 +/- 0.0172 | 0.1065 +/- 0.0637 |
| LAION-5B | 0.5794 +/- 0.0123 | 0.0228 +/- 0.0103 |

The previous 0.967-0.986 range must not be cited. The large drop for ImageNet and
LAION-5B shows that real-source shift, rather than a shared process signal,
explains a major part of the old result.
