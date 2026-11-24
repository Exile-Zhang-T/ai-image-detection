# Independent External Tests

Date: 2026-11-24

This document tests the already frozen deployment model on datasets that were
not used to fit or select it. No probe, threshold, or preprocessing choice was
changed after seeing these results. The later 512x512 test is an explicitly
labelled diagnostic intervention, not a replacement for the deployed
preprocessing.

## Deployment protocol

| Item | Value |
|---|---|
| Model | `wildfake-clipdino-mean-latefusion-v1` |
| Bundle | `artifacts/models/clipdino_mean_latefusion_v1.npz` |
| Bundle SHA-256 | `2cfa3e8d43973894c98db27b1361f2d4292b626b33f4ab4cd5164a4b40272a86` |
| Frozen threshold | `0.8605600703803945` |
| Decision | `model_score > threshold` means `ai` |
| Refit on external data | No |
| External threshold selection | No |
| Score meaning | Uncalibrated model score |

The main table reports AUROC and empirical TPR at at most 1% FPR. It also
reports the frozen-threshold operating point because keeping that threshold is
part of a deployment test. AUROC, TPR at 1% FPR, and fixed-threshold FPR answer
different questions and are not interchangeable.

## Data provenance

| Dataset | Official test rows | Real / fake | Input regime | Dataset revision | Licensing note |
|---|---:|---:|---|---|---|
| [CIFAKE](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset) | 20,000 | 10,000 / 10,000 | JPEG RGB, exactly 32x32 | `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31` | The HF metadata does not declare a dataset license. Used for evaluation only and not redistributed. |
| [Synthbuster+](https://huggingface.co/datasets/marco-willi/synthbuster-plus) | 2,800 | 200 / 2,600 | 13 fake generators, 200 images each; one 200-image real source | `dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5` | The HF metadata does not declare a dataset license. Used for evaluation only and not redistributed. |

The corresponding papers are CIFAKE (DOI
[10.1109/ACCESS.2024.3356122](https://doi.org/10.1109/ACCESS.2024.3356122))
and Synthbuster (DOI
[10.1109/OJSP.2023.3337714](https://doi.org/10.1109/OJSP.2023.3337714)).
The article licenses do not replace a missing dataset-specific license.

One likely-looking candidate,
`hmnshudhmn24/real-fake-ai-generated-art-images`, was rejected before
evaluation: the HF repository tree exposes fake images but no real-image
directory. A binary evaluation is impossible with that snapshot.

## CIFAKE: full official test

| System | AUROC [95% CI] | TPR@1% FPR [95% CI] | TPR at frozen threshold | FPR at frozen threshold |
|---|---:|---:|---:|---:|
| CLIP | 0.6516 [0.6446, 0.6591] | 0.0444 [0.0392, 0.0532] | 99.93% | 99.66% |
| DINO mean | 0.5729 [0.5651, 0.5809] | 0.0274 [0.0223, 0.0336] | 84.53% | 80.99% |
| **50:50 fusion** | **0.5794 [0.5715, 0.5875]** | **0.0265 [0.0213, 0.0323]** | **90.77%** | **88.40%** |

All 20,000 CIFAKE images decoded without corruption; all are JPEG RGB at
32x32. Both classes therefore share the same container and resolution, so the
result is not explained by the simple real-JPEG/fake-PNG shortcut.

The fusion AUROC is close to chance. A 90.77% fixed-threshold TPR is not useful
when the same operating point sends 88.40% of real images to the fake class.
The low 2.65% TPR at 1% FPR shows that changing only the threshold cannot repair
the ranking. The model scores are also saturated: the median fusion scores are
0.9908 for real images and 0.9956 for fake images.

## Resolution control

To distinguish a low-resolution failure from a CIFAKE-only failure, the same
500 real images and 500 images per generator were evaluated twice:

1. native resolution;
2. resized to 32x32 with Lanczos and encoded as JPEG-90.

| Generator | Native fusion AUROC | JPEG-32 fusion AUROC | AUROC drop |
|---|---:|---:|---:|
| BigGAN | 0.9374 | 0.5535 | 0.3839 |
| ADM | 0.7193 | 0.4924 | 0.2270 |
| GLIDE | 0.8956 | 0.4126 | 0.4829 |

This is an in-domain diagnostic, not a new external-generalisation estimate.
It shows that the deployed pipeline is highly sensitive to 32-pixel inputs. It
does not prove that resolution is the only difference between CIFAKE and the
training distribution: content, compression history, and generator family
also differ.

## Synthbuster+: full official test

| System | AUROC [95% CI] | TPR@1% FPR [95% CI] | TPR at frozen threshold | FPR at frozen threshold |
|---|---:|---:|---:|---:|
| CLIP | 0.6877 [0.6514, 0.7219] | 0.1765 [0.1265, 0.2173] | 54.85% | 29.00% |
| DINO mean | 0.6321 [0.5946, 0.6681] | 0.0738 [0.0046, 0.1042] | 36.42% | 17.00% |
| **50:50 fusion** | **0.6820 [0.6474, 0.7154]** | **0.1135 [0.0650, 0.1508]** | **34.92%** | **10.50%** |

All 2,800 images decoded without corruption. The 200 real Raise1K images are
PNG RGB, mostly about 1024 pixels wide. Of the fake images, 2,400 are PNG and
the 200 Firefly images are JPEG; one generator uses RGBA and the rest use RGB.
The full test contains 47 distinct original sizes. This is therefore an
external-distribution test, not a perfectly format- and resolution-matched
benchmark.

At the frozen threshold, fusion detects 34.92% of fakes but also sends 10.50%
of real images to the fake class. At the stricter 1% FPR point it detects only
11.35%. The frozen score threshold is therefore not transferable to this data.
CLIP alone has slightly higher overall AUROC than fusion (0.6877 versus 0.6820),
so the DINO branch does not provide a reliable external gain here.

### Per-generator results

The fixed-threshold TPR below uses the same frozen threshold for every
generator. `Paired win` compares each fake with the same-content real image
using the dataset's shared `image_id`; 50% is chance.

| Generator | Fixed TPR [95% CI] | Same-content paired win |
|---|---:|---:|
| FLUX.1-dev | 11.5% [7.8%, 16.7%] | 50.0% |
| FLUX.1-schnell | 20.5% [15.5%, 26.6%] | 63.5% |
| SD3-medium | 15.0% [10.7%, 20.6%] | 58.5% |
| DALL-E 2 | 40.0% [33.5%, 46.9%] | 80.5% |
| DALL-E 3 | 68.5% [61.8%, 74.5%] | 93.5% |
| Firefly | 31.0% [25.0%, 37.7%] | 69.5% |
| GLIDE | 63.5% [56.6%, 69.9%] | 90.0% |
| Imagen 3 | 12.5% [8.6%, 17.8%] | 54.5% |
| Midjourney v5 | 37.0% [30.6%, 43.9%] | 80.0% |
| Stable Diffusion 1.3 | 26.5% [20.9%, 33.0%] | 71.0% |
| Stable Diffusion 1.4 | 25.5% [20.0%, 32.0%] | 69.0% |
| Stable Diffusion 2 | 44.5% [37.8%, 51.4%] | 84.0% |
| Stable Diffusion XL | 58.0% [51.1%, 64.6%] | 84.5% |

Generator macro TPR at the frozen threshold is `0.3492 +/- 0.1921`, ranging
from 11.5% to 68.5%. The same-content fusion win rate has macro mean 73.0%,
but ranges from 50.0% for FLUX.1-dev to 93.5% for DALL-E 3. The heterogeneity,
not the macro average, is the deployment-relevant result.

### Matched 512x512 control

To reduce input-size and aspect-ratio effects, every image was center-cropped
and resized to 512x512 with Lanczos before the same frozen model was run.

| System | Native-input AUROC | 512x512-control AUROC |
|---|---:|---:|
| CLIP | 0.6877 | 0.6844 |
| DINO mean | 0.6321 | 0.6310 |
| Fusion | 0.6820 | 0.6821 |

The result is unchanged. The weak transfer is not rescued by matching the
input canvas size. Per-generator heterogeneity also remains: fusion paired
wins are 43.5% for FLUX.1-dev, 51.5% for Imagen 3, and 60.5% for SD3-medium,
versus 94.5% for DALL-E 3 and 90.5% for GLIDE.

## Interpretation

The frozen detector is credible on its reported in-domain and selected
cross-generator protocols, but the new external tests do not support a general
deployment claim:

- CIFAKE at 32x32 is effectively unusable: fusion AUROC is 0.579 and ranking
  remains close to chance even at a 1% FPR target.
- Modern-generation Synthbuster+ transfer is weak: fusion AUROC is 0.682 and
  TPR at 1% FPR is 11.35%.
- The failure is heterogeneous. Some older/diffusion sources transfer better,
  while FLUX.1-dev, Imagen 3, and SD3-medium are close to chance in the
  same-content control.
- Matching all images to a 512x512 canvas does not change the conclusion.

The practical implication is to treat the score as valid only inside the
declared benchmark/domain unless target-domain evidence exists. A deployment
needs an input-domain gate or abstention rule, and cross-domain calibration
cannot repair a near-chance ranking.

## Improvement experiment: routed 32x32 specialist

The CIFAKE failure suggests a concrete intervention rather than an
unqualified negative result:

1. route very small inputs away from the general detector;
2. train a dedicated low-resolution branch when labeled data for that regime
   is available;
3. keep the general model for its native domain.

We trained a new CLIP+DINO probe on the official CIFAKE train split. The train
split was divided into 70% fit, 15% development for selecting `C`, and 15%
calibration. The CIFAKE test split was never used for feature fitting, model
selection, or threshold choice.

We also found `378` exact byte-identical fake test images in both the official
train and test splits, with no real duplicates. All `378` were removed before
evaluating the improvement. The clean test contains `10,000` real and `9,622`
fake images.

| System on clean test | AUROC | TPR@1% FPR | TPR at fixed threshold | FPR at fixed threshold |
|---|---:|---:|---:|---:|
| Frozen general fusion | 0.5844 | 2.71% | 91.08% | 88.40% |
| **32x32 specialist: CLIP** | **0.9937** | **87.57%** | **89.14%** | **1.15%** |
| 32x32 specialist: DINO | 0.9809 | 70.83% | 70.89% | 1.01% |
| **32x32 specialist: fusion** | **0.9945** | **90.22%** | **89.83%** | **0.97%** |

The clean-test fusion AUROC improvement is `+0.4101`, and TPR at 1% FPR rises
from `2.71%` to `90.22%`. The specialist fusion's 1,000-draw bootstrap 95% CI
is `0.9939-0.9952` for AUROC and `87.87%-91.59%` for TPR at 1% FPR.

The fit-set size matters less than expected for this domain. These numbers do
not mean that only the listed number of labels is needed end-to-end: every
budget reuses the same fixed development set for `C` selection and the same
fixed calibration set for the threshold. These two sets contain 15,000 images
each, although threshold estimation uses only their real-image scores.

| Fit-set images per class | Fusion AUROC | TPR@1% FPR |
|---:|---:|---:|
| 50 | 0.9502 | 44.17% |
| 100 | 0.9700 | 57.09% |
| 250 | 0.9778 | 66.34% |
| 500 | 0.9873 | 76.98% |
| 1,000 | 0.9888 | 80.38% |
| 2,500 | 0.9907 | 83.80% |
| 5,000 | 0.9930 | 85.95% |
| 10,000 | 0.9935 | 88.36% |
| 42,500 | 0.9945 | 90.22% |

This is a real but bounded improvement. It does not make the general detector
universal, and it is not zero-shot. Its value is to turn the observed
low-resolution failure into a deployable design choice: detect the input
regime, use a specialist there, and avoid applying the high-resolution
detector blindly. The specialist is saved as
`artifacts/models/cifake32_clipdino_specialist_v1.npz`. The implemented router
uses the specialist only when the image's largest side is at most 32 pixels;
larger inputs remain on the general model because no evidence exists that the
specialist transfers beyond the tested regime.

This specialist result is one fixed-split pilot. The bootstrap interval covers
test-sampling uncertainty, not training-split variance; a five-seed replication
is still desirable before treating the exact 0.9945 value as a paper-level
estimate.

The remaining modern-generator weakness requires a separate intervention.
The results support testing source-balanced augmentation, a CLIP-dominant
fallback for unknown high-resolution domains, and few-shot/domain-adaptive
probes trained on a small labeled sample from each new generator. Because the
current Synthbuster+ test was already inspected, those methods must be selected
on its validation split or a new untouched test set before making a final
generalisation claim.

A simple retrospective ablation also supports reducing the DINO weight for
unknown domains: CLIP-only improves AUROC from 0.5794 to 0.6516 on CIFAKE and
from 0.6820 to 0.6877 on Synthbuster+. This is not enough for deployment, and
the choice must not be presented as an unbiased model-selection result.

## Verification

- Batch inference and the single-image CLI produce the same fixture scores; the
  maximum absolute difference was `1.11e-16`.
- External label mappings are covered by unit tests.
- The strict `>` threshold rule is covered by a unit test.
- Dataset parquet SHA-256 values, split sizes, formats, modes, and resolutions
  are recorded in the result JSON.
- CIFAKE AUROC and TPR@1% FPR intervals use 1,000 stratified bootstrap draws.
  Synthbuster+ and the 512x512 control use the same procedure. Fixed-threshold
  counts and Wilson intervals are stored, allowing an exact operating-point
  audit.
- The specialist experiment reports exact train/test image-hash overlap and
  removes every overlapping test image before evaluation.

## Reproduction

Re-download the pinned dataset snapshots first:

```bash
mkdir -p data/external/CIFAKE
curl -L --fail \
  'https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset/resolve/6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31/data/test-00000-of-00001.parquet?download=true' \
  -o data/external/CIFAKE/test-00000-of-00001.parquet

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="marco-willi/synthbuster-plus",
    repo_type="dataset",
    revision="dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5",
    allow_patterns=["data/test-*", "README.md"],
    local_dir="data/external/synthbuster_plus",
    max_workers=4,
)
PY
```

```bash
# CIFAKE
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/external_validation.py \
  --dataset cifake \
  --parquet 'data/external/CIFAKE/test-00000-of-00001.parquet' \
  --output experiments/external/cifake_test.json \
  --batch-size 64 \
  --bootstrap 1000

# Synthbuster+ native inputs
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/external_validation.py \
  --dataset synthbuster \
  --parquet 'data/external/synthbuster_plus/data/test-*.parquet' \
  --output experiments/external/synthbuster_test.json \
  --batch-size 32 \
  --bootstrap 1000

# Synthbuster+ matched-canvas control
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/external_validation.py \
  --dataset synthbuster \
  --parquet 'data/external/synthbuster_plus/data/test-*.parquet' \
  --output experiments/external/synthbuster_square512.json \
  --batch-size 32 \
  --square-size 512 \
  --bootstrap 1000

# In-domain 32x32 resolution control
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/external_resolution_control.py \
  --samples-per-class 500 \
  --batch-size 32 \
  --bootstrap 300

# Routed 32x32 specialist and label-budget curve
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/train_cifake_specialist.py \
  --batch-size 64 \
  --bootstrap 1000

# Example routed inference
python scripts/predict_routed.py path/to/image.png
```

The CIFAKE result JSON is
`experiments/external/cifake_test.json`; Synthbuster+ results are in
`experiments/external/synthbuster_test.json` and
`experiments/external/synthbuster_square512.json`. The in-domain resolution
control is `experiments/external/resolution_control.json`.
The specialist metrics and learning curve are in
`experiments/external/cifake_specialist.json`.

After evaluation, the approximately 3.7 GiB Synthbuster+ raw snapshot was
removed. The two small CIFAKE parquet files (about 49 MiB total) were retained,
while the approximately 557 MiB of transient specialist feature caches were
deleted. Dataset revisions, file sizes, and all nine Synthbuster+ file SHA-256
values remain in the JSON, so the exact snapshot can be restored without
retaining those images in the repository.

## Secondary modern-branch check (2026-11-24)

Synthbuster+ was already inspected during the negative-transfer diagnosis, so
this is a secondary check, not an untouched benchmark. No model, threshold, or
calibration was fitted on it.

- Legacy fusion: AUROC 0.6820, TPR@1% 0.1135.
- Modern CLIP branch: AUROC **0.8085**, TPR@1% 0.1412.
- Per-generator: FLUX.1-dev 0.491→0.868, Imagen 3 0.508→0.815, SD3-medium
  0.567→0.779, SDXL 0.832→0.903; DALL-E 2 and GLIDE are mixed/worse.
- The router sends **97.7%** to legacy, 0.2% to modern, 2.1% to abstain; the
  system inherits legacy (fixed-threshold TPR 34.4%, FPR 10.6%, ECE 0.2265).
- The modern branch's own fixed threshold transfers badly (TPR 1.31%, FPR 0.00%).

Interpretation: ranking can improve on a third domain while routing and
calibration do not transfer. Target-domain routing/calibration is still
required. Full detail: [`SYNTHBUSTER_SECONDARY.md`](SYNTHBUSTER_SECONDARY.md);
report: `experiments/system/synthbuster_modern_eval.json`.

