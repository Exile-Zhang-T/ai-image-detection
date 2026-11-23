# Model Freeze

Status: **frozen for implementation**

Model version: `wildfake-clipdino-mean-latefusion-v1`

Freeze date: 2026-11-05

Runtime requirement: Python 3.10 or newer.

## Final detector

The final detector is a two-branch late fusion:

1. **CLIP branch**
   - Backbone: `openai/clip-vit-base-patch32`
   - Feature: `hidden_states[10][:, 0]`
   - Dimension: 768
   - Preprocessing: RGB resize to 128x128 with Lanczos, then JPEG quality 90
   - Probe: `StandardScaler` + balanced L2 logistic regression
   - Selected `C`: 0.01

2. **DINO branch**
   - Backbone: `facebook/dinov2-small`
   - Feature: mean of `last_hidden_state[:, 1:]` patch tokens
   - Dimension: 384
   - Preprocessing: native RGB image passed through the frozen DINO image
     processor
   - Probe: `StandardScaler` + balanced L2 logistic regression
   - Selected `C`: 1.0

3. **Fusion**
   - Compute each branch's probability for the AI class.
   - Return their unweighted 50:50 average:

   ```text
   model_score = 0.5 * P_AI(CLIP) + 0.5 * P_AI(DINO mean)
   ```

The score is a model score, not a calibrated probability. CLI output must use
`model_score`. `calibrated_probability` remains `null` until a target-domain
calibration study and protocol are frozen.

## Decision rule

- Frozen threshold: `0.8605600703803945`
- Threshold source: 99th percentile of the two-branch fusion score over
  validation real images only
- Decision: `model_score > threshold` is `ai`; otherwise `real`

The threshold was not selected on the test split.

## Data and split

- Data ID: `research-handoff-wildfake-30k`
- Rows: 30,000
- AI-generated: 19,500
- Real: 10,500
- Fake generators: 26
- Real sources: 6
- Split: 70/15/15, stratified by `group x condition`, seed 0
- Train / validation / test: 20,984 / 4,508 / 4,508

This model-freeze evaluation is an in-distribution held-out split. Every
generator and real source appears in training and test. It is **not** a
leave-one-generator-out estimate. Cross-generator claims must use the separate
LOGO and external-validation results.

## Frozen artifacts

- Bundle: `artifacts/models/clipdino_mean_latefusion_v1.npz`
- Bundle SHA-256:
  `2cfa3e8d43973894c98db27b1361f2d4292b626b33f4ab4cd5164a4b40272a86`
- Training/evaluation report:
  `artifacts/models/clipdino_mean_latefusion_v1.json`
- Exporter: `scripts/export_frozen_model.py`
- Runtime helper: `src/aidetect/inference.py`

The bundle contains only scaler and logistic-probe parameters. Backbone weights
are loaded by the frozen Hugging Face model IDs above and are not copied into
this repository.

## Routed 32x32 specialist (post-freeze)

The original frozen model remains unchanged. To address its measured 32x32
failure, a separate specialist was trained on the official CIFAKE train split:

- artifact: `artifacts/models/cifake32_clipdino_specialist_v1.npz`;
- artifact SHA-256:
  `43c625bd6e3873b39ae6cc1b3d1bea59cbd43b4a543fb8094e2e1cbca71d6ac2`;
- router: inputs whose largest side is at most 32 pixels use the specialist;
- larger inputs continue to use `wildfake-clipdino-mean-latefusion-v1`;
- clean-test AUROC: 0.9945;
- clean-test TPR at 1% FPR: 90.22%;
- exact train/test image duplicates removed before evaluation: 378.

This specialist requires labeled low-resolution training data. It is not a
zero-shot fix and does not remove the modern-generator failure boundary.

## Frozen evaluation

| Measurement | Value |
|---|---:|
| CLIP validation AUROC | 0.9701 |
| DINO mean validation AUROC | 0.9598 |
| Fusion validation AUROC | 0.9785 |
| Held-out test AUROC | 0.9761 |
| Test TPR at 1% FPR | 0.6837 |
| Test FPR at frozen threshold | 0.9398% |
| Test TPR at frozen threshold | 68.30% |

These numbers must not be compared with WildFake LOGO, OpenFake, StyleGAN3, or
Reddit numbers without carrying their split and data labels.

## CLI contract

Successful inference must emit JSON with:

```json
{
  "model_score": 0.0,
  "threshold": 0.8605600703803945,
  "prediction": "real",
  "calibrated_probability": null,
  "model_version": "wildfake-clipdino-mean-latefusion-v1"
}
```

Requirements:

- Input formats: JPEG and PNG.
- CPU must be supported; MPS may be used if available.
- Pretrained-weight download must be opt-in.
- Offline operation must work when the Hugging Face cache is populated.
- Errors must be explicit for missing images, unsupported formats, corrupt
  images, missing model assets, and invalid model versions.

Reference fixtures and expected scores:

| Input | Expected label | `model_score` | Absolute tolerance |
|---|---|---:|---:|
| `tests/fixtures/real_imagenet_sample.png` | `real` | 0.6502269765005974 | 5e-4 |
| `tests/fixtures/ai_biggan_sample.jpg` | `ai` | 0.9897354599926206 | 5e-4 |

## Reproduction

```bash
python scripts/export_frozen_model.py \
  --clip-cache /path/to/wildfake_features.npz \
  --dino-cache /path/to/wildfake_patch_features_corrected.npz
```

Source cache checksums are recorded in
`artifacts/manifests/wildfake-30k.json`.

## Limitations

- High-quality GAN faces remain the weakest slice.
- Real-world social-media images remain substantially harder than WildFake.
- The full 20,000-image CIFAKE test at 32x32 gives fusion AUROC 0.579; an
  in-domain same-sample 32x32 control also collapses, so very low resolution is
  outside the useful input domain.
- The full 2,800-image Synthbuster+ test gives fusion AUROC 0.682 and TPR at 1%
  FPR 0.113; modern-generator transfer remains highly heterogeneous.
- Corrected strict leave-one-real-source-out AUROC ranges from 0.579
  (LAION-5B) to 0.942 (Church); ImageNet is 0.758. Source shift remains a major
  limitation.
- The model score is not calibrated.
- The final deployment checkpoint is trained across all generators; unseen
  generator performance must be read from the separate LOGO experiments.
- This freeze chooses one implementation artifact. It does not erase the
  negative evidence for patch-only, low-token, spectral, or one-class methods.
- The separately evaluated SD1.4 diffusion-prior residual is weak as a standalone
  detector and is not part of the frozen inference bundle.
