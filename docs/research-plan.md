# Research Plan

## 0. Framing

Most work in this area proposes another detector. This project starts from a different
question: **what evidence is the detector actually using, and how much of it survives a
change of generator?**

That framing matters because the benchmark itself contains shortcuts. If real and
synthetic images differ in JPEG quality, resolution or content distribution, a detector
can score highly without learning anything about generation. Several 2024-2026 papers
document exactly this failure mode. We therefore treat *measurement* as the first-class
contribution and the detector as the instrument.

## 1. Hypotheses

**H1 (content shortcut).** A meaningful fraction of frozen-foundation-model accuracy on
GenImage comes from content/class priors. Prediction: accuracy drops when real images are
matched to synthetic images by ImageNet class and by low-level processing statistics.

**H2 (redundancy of cues).** Spectral residual features and semantic features are only
partially independent. Prediction: the conditional mutual information between spectral
cues and the label, given semantic features, is small compared with the marginal mutual
information. If true, the "complementary cues" story needs to be weakened.

**H3 (generative classifiers generalise better).** For a fixed frozen representation, a
class-conditional Gaussian / Mahalanobis rule transfers better across generators than a
discriminatively trained linear probe, because the probe can exploit generator-specific
directions while the class-conditional model only uses each class's own covariance.

**H4 (risk control is possible).** A distributionally robust threshold selected on
calibration generators can bound the false-positive rate on an unseen generator at a
measurable cost in coverage.

## 2. Experimental design

### E0 — Data audit (before any modelling)

- Resolution, aspect ratio, JPEG quality factor and file size distributions per generator.
- ImageNet class distribution of real vs. synthetic subsets.
- Exact and perceptual duplicate detection across splits.
- Split by **source image identity**, never by generated file.

Output: `experiments/data_audit/` summary tables. No model is trained until this passes.

### E1 — Frozen features

- CLIP ViT-B/32 (primary, matches the proposal baseline).
- DINOv2 / DINOv3 (secondary, if compute allows) to test whether conclusions are
  backbone-specific.
- Features: global embedding, plus patch-token statistics (mean, variance, kurtosis).
- Spectral features: azimuthal power-spectrum profile, high-pass residual statistics,
  peak-to-local-baseline ratios at candidate upsampling frequencies.

### E2 — Decision rules on a fixed representation

Same features, four rules:

1. Logistic regression / linear probe.
2. k-NN (cosine and Euclidean).
3. Class-conditional Gaussian with shared or per-class covariance (LDA/QDA).
4. Calibrated score ensemble.

Evaluate on: seen-generator test split, unseen-generator (ADM, GLIDE), and each under
JPEG / resize / blur / noise.

### E3 — Information decomposition

- Linear CCA between the semantic and spectral feature blocks.
- Conditional mutual information estimates (k-NN estimator) for
  `I(spectral; label | semantic)`.
- Per-sample error overlap: do the two families fail on the same images?

### E4 — Risk control

- Split-conformal threshold on calibration generators; measure coverage on held-out
  generators.
- Worst-case / group-robust threshold selection.
- Report the coverage–FPR Pareto frontier per generator.

### E5 — Minimal learned detector

Only after E2-E4: test whether a small learned residual branch adds anything beyond the
best fixed decision rule. This keeps the learned component accountable to a baseline.

## 3. Metrics

- AUROC, balanced accuracy, TPR at FPR = 1% and 0.1%.
- Brier score and expected calibration error.
- Per-generator and per-transformation breakdowns (never only an average).
- Coverage at a fixed risk level for E4.

## 4. Compute plan

Frozen feature extraction is the dominant cost; probes are cheap. On an M4 Max with 48 GB
unified memory we target:

- 2,000-4,000 images per generator per condition.
- 224×224 inputs for CLIP; 256×256 for spectral analysis.
- Feature extraction cached to disk; all downstream experiments run from the cache.

## 5. Milestones

| Week | Milestone |
|---|---|
| 7 | Repository, data access, audit protocol |
| 8 | Data audit complete; frozen feature extraction pipeline |
| 9 | Baselines on seen generators; first cross-generator results |
| 10 | Decision-rule comparison; spectral features |
| 11 | Information decomposition; risk-control experiments |
| 12 | Consolidate results; negative results documented; figures |
| 13 | Technical report and presentation |

## 6. What counts as success

A clean answer to RQ1-RQ3, even if the answer is "the cues are redundant" or "the
foundation model is mostly using content". A negative result with a controlled
experiment is a result. An unverified positive claim is not.
