# CLIP + DINOv2 Local Complementarity Audit

Date: 2026-12-03

## Purpose

Preserve the project's CLIP + DINOv2 dual-encoder story while testing it
honestly. The question is not whether a fusion model can be fitted; it is
whether DINOv2's patch-derived representation supplies complementary evidence
that survives generator and dataset shift.

The final project may still recommend CLIP-only for an unknown domain, but the
dual-encoder system remains a required and central comparator rather than being
removed from the narrative.

## Research Questions

**RQ1. Local feature value.** Do DINOv2 patch statistics outperform CLIP on any
reproducible fake-image subgroup?

**RQ2. Complementarity.** When CLIP is wrong, does DINOv2 recover a meaningful
number of those examples without creating more errors?

**RQ3. Fusion value.** Do fixed late fusion, feature concatenation, a learned
global weight, and a per-image gate improve low-false-positive detection over
CLIP-only on matched samples?

**RQ4. Transfer boundary.** Which gains, if any, survive modern-generator,
low-resolution, face-GAN, and real-network-image tests?

## Hypotheses

**H1.** DINOv2 patch statistics can provide local evidence on selected
GAN/face-like subgroups.

**H2.** That local evidence is not sufficiently stable to produce a universal
CLIP + DINOv2 gain across modern generators.

**H3.** A learned gate can reweight existing experts but cannot create robust
complementary evidence when the second expert is weak or mis-calibrated on the
target domain.

H1-H3 are pre-registered alternatives, not foregone conclusions. A negative
result is acceptable and must be reported with its exact scope.

## Data and Leakage Protocol

- WildFake supplies the controlled multi-generator benchmark and 29-dimensional
  DINOv2 patch statistics.
- OpenFakeTiny supplies modern-generator validation and untouched test splits.
- CIFAKE supplies a format- and resolution-controlled 32x32 stress test.
- Synthbuster+ supplies modern generators with heterogeneous source pipelines.
- StyleGAN3 supplies a separate face-GAN domain.
- Model selection uses training and validation data only.
- External test sets are opened only after methods and thresholds are frozen.
- Splits retain generator/source groups where the source cache permits it.
- Per-generator results are primary; a pooled average cannot hide a failed
  generator family.

## Required Comparators

1. CLIP-only.
2. DINOv2 mean-token-only.
3. DINOv2 29-dimensional patch-statistics-only.
4. Fixed 50:50 CLIP + DINO mean-token fusion.
5. Feature concatenation with DINO mean-token features.
6. Feature concatenation with DINO patch-statistics.
7. Learned global CLIP-first weight.
8. Per-image residual reliability gate.

The first six are the main local-complementarity comparisons. The learned
weights are secondary controls and must not replace the fixed dual-encoder
comparison.

## Metrics

Primary:

- TPR at 1% FPR.
- Per-generator/family TPR at 1% FPR.

Secondary:

- AUROC.
- Paired delta with family-level bootstrap interval where generator IDs exist.
- CLIP-error recovery and newly introduced errors at each method's 1%-FPR
  operating point.
- Coverage-risk curves for the detector system.

Decision rules:

- A universal DINO gain requires consistent improvement over CLIP in at least
  four of six external tests and no severe family-level regression.
- A local DINO gain may be claimed only for named subgroups where the
  improvement is stable across seeds and supported by a confidence interval.
- A single pooled AUROC increase is insufficient.
- We do not claim that DINOv2 is universally useless; we report where it helps
  and where it fails.

## Deliverables

- A pure, tested complementarity-metrics module.
- A five-seed local patch benchmark.
- A canonical external comparison using the deployed CLIP and DINO mean-token
  feature paths.
- JSON result files with source hashes and protocol metadata.
- One figure and one Chinese/English-ready technical report.
- Presentation talking points that preserve the CLIP + DINO dual-encoder
  narrative while stating the measured boundary.

## Non-goals

- Claiming state-of-the-art performance.
- Replacing the dual-encoder project with CLIP-only.
- Using external test labels for model selection.
- Treating JPEG/PNG container differences as a semantic real-vs-fake cue.
- Training a larger gate before the underlying expert complementarity is
  established.
