# Classifier-level MoE Gate

Status: complete for the proxy-reliability experiment. The final decision is **KEEP_CLIP_ONLY**. Exact pixel-quality features from the public raw-image stream were not completed because the download stalled at the storage provider; the implementation keeps the exact extractor but reports the proxy experiment separately.

## 1. Research question

Can a CLIP-first reliability gate combine frozen CLIP and DINOv2 experts and improve low-false-alarm detection on unseen generator families without reducing performance on the legacy WildFake domain?

The gate does not receive dataset names, generator names, split labels, or target labels as input features.

## 2. Data and leakage protocol

| Dataset | Role | OOF folds |
|---|---|---|
| WildFake | Legacy-domain fitting and non-regression | Five generation-group-isolated folds over 25,492 non-test rows |
| OpenFakeTiny core train + validation | Modern-domain gate fitting and validation | Five label-stratified folds over 2,500 non-test rows |

The WildFake test split contains 4,508 rows. It was not included in OOF generation, gate fitting, model selection, or the current evaluation. OpenFakeTiny `core_test` contains 1,250 rows and was also excluded.

WildFake uses generation-group-isolated OOF folds because it contains enough distinct fake-generator and real-source groups. OpenFakeTiny contains only two real-source groups, so five group-isolated folds would leave some folds without a Real class. Its OOF scores therefore use label-stratified row folds; its final `core_test` remains generator-disjoint.

Source hashes:

| Cache | SHA-256 |
|---|---|
| WildFake CLIP | `e77d55a50a8308f1bf6c469c2f608c96da27a7c6110000154243fda354831089` |
| WildFake DINOv2 mean tokens | `6946d17ea99b8a7218a54fa64ea41e260db480abd76d68663fb0d029811f15e7` |
| OpenFakeTiny | `d24fe99f678e49799c84749ec71d3fc6ed32e16163ffa2e7a251a7eadf35a994` |

## 3. Experts and baselines

The current OOF experiments use:

```text
CLIP expert: frozen CLIP ViT-B/32 layer-10 CLS, 768 dimensions
DINO expert: frozen DINOv2-small patch-token mean, 384 dimensions
```

The control set includes CLIP-only, DINO-only, fixed 50:50 fusion, global learned weight, score stacking, a residual logistic gate, feature concatenation, and a domain-balanced joint classifier.

The residual gate has the form:

```text
p_final = p_clip + lambda(x) * (p_dino - p_clip)
0 <= lambda(x) <= 0.5
```

The current score-only gate receives:

```text
clip_logit
dino_logit
abs(clip_logit - dino_logit)
clip_entropy
dino_entropy
```

The planned high-frequency-energy, blur, and JPEG-blockiness inputs are not included in the reported gate. The quality-feature extractor exists, but the full image stream has not finished processing. The current artifact is named `moe_gate_v1_score_only.npz` and must not be described as the full reliability gate.

## 4. Validation results

Hyperparameters were selected on OOF validation rows only. The table reports macro averages over WildFake and OpenFakeTiny.

| Method | Macro AUROC | Macro TPR at 1% FPR |
|---|---:|---:|
| CLIP only | 0.8492 | 0.2641 |
| DINO only | 0.7427 | 0.0537 |
| Fixed 50:50 | 0.8507 | 0.2397 |
| Global weight | 0.8622 | 0.2774 |
| Score stacker | 0.8575 | 0.2601 |
| Residual logistic, score-only | 0.8630 | 0.2648 |
| Feature concatenation | 0.8056 | 0.2002 |
| Joint domain-balanced | 0.8197 | 0.3071 |

The joint classifier uses CLIP layer-10 CLS concatenated with DINOv2 patch standard deviation in both domains. This differs from the DINOv2 mean-token expert used by the residual gate.

## 5. Paired family bootstrap

The residual gate improves AUROC over CLIP-only by `0.0182`, but the 95% family-bootstrap interval is `[-0.0036, 0.0541]` and includes zero. The TPR-at-1%-FPR gain is `0.0135`, with interval `[-0.0507, 0.0992]`.

Against the global learned weight, the residual gate changes AUROC by `0.0007` with interval `[-0.0034, 0.0071]`. The TPR change is `0.0006` with interval `[-0.0200, 0.0095]`.

These intervals do not support a stable advantage for the per-image gate over the global weight.

## 6. Current interpretation

The score-only residual gate does not meet the planned simplicity and effect-size requirements.

- Its improvement over the global weight is smaller than the decision threshold.
- Its macro TPR at 1% FPR is lower than the global weight.
- The family bootstrap intervals include zero.
- The domain-balanced joint classifier has a higher macro TPR, although lower macro AUROC.

The final decision for the tested proxy setup is to keep CLIP-only. The residual gate, global weight, score stacker, fixed fusion, and domain-balanced joint classifier do not provide a stable improvement at the fixed low-false-alarm criterion.

The abstention contract also fails. With a predeclared target of at most `25%` answered-set error and at least `80%` coverage, neither the global-weight nor score-only residual model found a valid calibration threshold on the held-out OOF fold. Both results are recorded as `satisfied=false`. This means the current evidence does not support claiming that abstention lowers error at useful coverage.

## 6.1 Five-seed proxy experiment

Reliability features were reconstructed from the complete cached spectral statistics:

```text
high_frequency_energy_proxy = band_high
blur_score_proxy = 1 / (1 + positive residual standard deviation)
jpeg_blockiness_score_proxy = hypot(jpeg_grid_x, jpeg_grid_y)
```

The proxy gate and globally shared CLIP/DINO patch-std experts were evaluated over five OOF seeds.

| Method | Macro AUROC | Macro TPR at 1% FPR |
|---|---:|---:|
| CLIP only | 0.7161 ± 0.0158 | 0.1196 ± 0.0378 |
| Global weight | 0.6784 ± 0.0306 | 0.0678 ± 0.0355 |
| Residual gate | 0.6965 ± 0.0316 | 0.0908 ± 0.0483 |

The residual gate beat CLIP on macro TPR in only one of five seeds.

## 6.2 External tests

| Test | CLIP AUROC / TPR@1% | Residual gate AUROC / TPR@1% |
|---|---:|---:|
| WildFake test | 0.8549 / 0.2442 | 0.8852 / 0.2242 |
| OpenFake core test | 0.9356 / 0.5764 | 0.8634 / 0.4154 |
| OpenFake Reddit | 0.8685 / 0.4422 | 0.7767 / 0.2627 |
| CIFAKE clean test | 0.7647 / 0.1027 | 0.5341 / 0.0434 |
| Synthbuster+ | 0.8037 / 0.2558 | 0.7086 / 0.1912 |
| StyleGAN3 | 0.5701 / 0.0210 | 0.5290 / 0.0148 |

CLIP-only is retained because the more complex candidates do not improve the fixed low-false-alarm criterion on genuinely external data.

## 7. Not run

| Candidate | Status | Reason |
|---|---|---|
| Residual MLP | NOT_RUN | The logistic gate did not clear the simplicity gate. |
| Soft classifier mixture | NOT_RUN | No independently validated third expert. |
| Hard domain router | PRIOR_EVIDENCE_ONLY | Existing router evaluation is separate and frozen. |
| Resolution-override router | PRIOR_EVIDENCE_ONLY | Existing system kernel evaluation is separate. |
| Size-only router | DIAGNOSTIC_ONLY | Not part of the main claim. |

## 8. Reproduce

```bash
PYTHONPATH=src python scripts/build_moe_oof_scores.py \
  --clip-cache /path/to/wildfake_features.npz \
  --dino-cache /path/to/wildfake_patch_features_corrected.npz \
  --dataset-id wildfake --invert-labels \
  --json-out experiments/moe/oof_scores.json \
  --npz-out experiments/moe/oof_scores.npz

PYTHONPATH=src python scripts/build_moe_oof_scores.py \
  --format openfake \
  --openfake-cache /path/to/openfake_tiny_features.npz \
  --dataset-id openfake --fold-strategy stratified \
  --json-out experiments/moe/oof_scores_openfake.json \
  --npz-out experiments/moe/oof_scores_openfake.npz

PYTHONPATH=src python scripts/fit_moe_gates.py \
  --oof experiments/moe/oof_scores.npz \
  --oof experiments/moe/oof_scores_openfake.npz \
  --report-json experiments/moe/gate_selection_report.json \
  --artifact-npz artifacts/models/moe_gate_v1_score_only.npz

PYTHONPATH=src python scripts/evaluate_moe_gates.py \
  --oof experiments/moe/oof_scores.npz \
  --oof experiments/moe/oof_scores_openfake.npz \
  --gate-artifact artifacts/models/moe_gate_v1_score_only.npz \
  --report-json experiments/moe/validation_evaluation.json

PYTHONPATH=src python scripts/evaluate_joint_baselines.py
```

## 9. Limitations

- The current result is based on OOF validation, not the untouched external test splits.
- The full eight-feature gate is not complete.
- The WildFake and OpenFake OOF fold protocols differ for the reason stated above.
- Feature-concatenation and joint controls use DINOv2 patch standard deviation, while the residual gate uses DINOv2 patch mean.
- No five-seed gate sweep has been run.
- No go/no-go decision is final until the quality features and external tests are complete.
