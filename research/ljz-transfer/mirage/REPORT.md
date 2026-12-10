# Mirage target-domain adaptation pilot

Date: 2026-11-24. Owner: ljz. Repository commit: 263588f33227357c4a035dce72548333b7f08465.

## Protocol

Dataset: Yunncheng/Mirage-Test at 820a191bb0844ae74a1bd9eb57b28268257a4053. The prior 80-image pilot was assigned to development. A new 80-image test set used seed 20261125, excluding development paths, with 10 real and 10 fake per Animal/Human/Object/Scene stratum. Selection occurred before inference. SHA-256 checks found no exact development/test overlap and no exact duplicates within test. Perceptual and original training-set overlap remain unverified.

All candidate inputs convert to RGB, preserve aspect ratio and resize to a maximum side of 2048 with Lanczos, then use a PNG intermediate. The frozen modern probe is selected explicitly for this target-domain experiment. Its threshold maximizes development balanced accuracy, with the smallest threshold breaking ties. Threshold 0.01372787427365626 was frozen before test inference. No probe weights were trained. This adaptation uses 80 labeled target-domain development examples.

## Held-out results

| Method | Correct / all inputs | Accuracy | AI detected / 40 | Real false positives | Input failures / abstentions |
|---|---:|---:|---:|---:|---:|
| Original system, original images | 23/80 | 28.75% | 13/40 | 4/14 accepted real | 26 / 1 |
| Resize policy + original routing | 42/80 | 52.5% | 13/40 | 11/40 | 0 / 1 |
| Resize + modern branch + development threshold | 64/80 | 80% | 32/40 | 8/40 | 0 / 0 |

Errors and abstentions count as unresolved outcomes in end-to-end accuracy. The modern branch AUROC on all 80 normalized images is 0.873125, versus 0.50625 for legacy. The original routing on normalized inputs selects legacy 78 times, modern once and unknown once.

The candidate improves accuracy by 27.5 percentage points over the same-input resized routing baseline. Paired stratified image bootstrap (5,000 samples) gives a 95% interval of +15 to +40 points. Discordant outcomes: 28 improvements and 6 regressions; exact paired binomial/McNemar p=0.000195. These are exploratory within-dataset image-level statistics, without generator/source-cluster correction.

Per-domain candidate accuracy: Animal 17/20, Human 17/20, Object 16/20, Scene 14/20. Candidate confusion matrix (real, fake): [[32,8],[8,32]]. Both recall and specificity are 80%.

## Interpretation

The pilot supports a material improvement on a held-out subset of the same target dataset. The modern representation provides better ranking, and development-selected thresholding makes that ranking usable. Fixed target-domain branch selection avoids the observed automatic-routing errors. This result does not validate a universal router. The 20% real-image false-positive rate remains too high for a low-false-alarm claim. Forty real test images cannot establish a 1%-FPR operating point.

The next validation should include larger independent real-image samples, new sources/generator families and a threshold selected for the team's agreed false-positive budget. Once inspected, this test set should remain a reported evaluation set rather than become a repeated tuning target.

## Artifacts

- protocol.json records immutable revision, development/test filenames and predefined candidate policy.
- frozen_candidate.json records the development-selected threshold.
- dev.json and test.json contain image hashes and complete original/normalized model outputs.
- summary.json contains candidate metrics and the original-system end-to-end comparison.
- ../local_optimize.py reruns the experiment and resumes saved per-image results.
- ../initial/environment.txt records the isolated Python dependencies.

Experimental adaptation. Production model bundles were not modified.


Local review revision: see [review response](../review/REPORT.md) for labeled baseline intervals, ablations, Wilson intervals and development-FPR profiles.
