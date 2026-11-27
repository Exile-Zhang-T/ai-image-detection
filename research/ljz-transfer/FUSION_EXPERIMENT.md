# YR follow-up: low-FPR branch fusion

This research experiment starts from PR #28 commit `a0b86c9`, retaining its
historical evidence. Production model bundles, router, and web UI are unchanged.

## Frozen protocol

All previously inspected CommunityForensics scores and the second-dataset
adaptation/holdout scores are now **development data**, not fresh validation.
Exact hashes are deduplicated. Source/label strata are divided deterministically
into 60% selection and 40% calibration; no row is used by both partitions.
This gives the new candidate target-benchmark label access that the original
PR #28 cross-source profiles did not have. Therefore the comparison is target
adaptation, not improved zero-shot generalization. Legacy-only and modern-only
controls calibrated on the same data are included as method ablations.

Seven predeclared candidates compare legacy, modern, 25/50/75% modern logit
fusion, maximum, and minimum branch scores. Selection maximizes macro
source-stratum AI recall at an empirical pooled 5% real-image FPR. Strata with
fewer than 20 AI images do not contribute to the selection objective.

Selection chose **50:50 logit fusion**. Independent calibration has 477 real
images. The frozen primary conservative threshold is **0.5924237173189411**;
the secondary empirical threshold is **0.49066981633062645**. Strict `>` is used.
The order-statistic rule has a nominal IID same-population interpretation only;
source clustering, distribution shift and cross-platform score differences
prevent a universal false-positive guarantee. Fusion scores are not calibrated
probabilities.

Before requesting new samples, 600 distinct row offsets were randomly selected
from 51,836 CommunityForensics rows with seed 2026112408. Prior hashes and prior
image names are excluded conservatively. No test score selects the candidate,
threshold or preprocessing. Other candidates reported on the test are diagnostic
comparisons, not permission to select a new winner from the test.

## Data access and missingness

The public dataset viewer returns image bytes without requiring the 206 GB full
dataset download. The repository revision is checked before and after access;
the viewer itself is not revision-addressable. Actual bytes are SHA-256 hashed.
HTTP rate limits receive backoff. Some rows exceed the viewer's 300 MB Parquet
scan limit and are explicitly recorded as missing. Such missingness may depend
on image size/source, so the available subset is not a representative benchmark.

Images are stored only in `.cache/fusion-validation/` (Git ignored). The runner
uses existing official local backbone weights, CPU, four Torch threads, and the
same RGB/2048px/Lanczos input normalization for every compared policy.

## Completion status (2026-11-27)

The acquisition and inference stages are now complete. All 600 predeclared
offsets were attempted: 94 rows exceed the viewer's 300 MB Parquet scan limit,
and 56 more were excluded as prior exact hashes, prior image names or
duplicates, leaving **450 evaluated images (184 real / 266 AI) with 0 inference
errors**. The earlier 43-image `REPORT.md` was a mid-download snapshot and has
been regenerated from the completed predictions. `protocol.json` was not
touched: candidate, validation thresholds and test offsets remain as frozen
before new data access, and `freeze` was not rerun.

| Policy | Accuracy | AI TPR | Real FPR | FPR Wilson 95% |
|---|---:|---:|---:|---|
| `original_router` | 63.78% | 51.50% | 8.70% | 5.42%–13.66% |
| `pr28_primary` | 54.00% | 23.31% | 1.63% | 0.56%–4.68% |
| `logit50_conservative` (frozen primary) | 60.00% | 33.08% | 1.09% | 0.30%–3.88% |
| `logit50_empirical` | 63.56% | 41.35% | 4.35% | 2.22%–8.34% |

Paired image bootstrap against the PR #28 conservative profile: TPR **+9.77 pp**
`[+5.64, +14.29]` (gained 31, lost 5 positive decisions); FPR **−0.54 pp**
`[−1.63, +0.00]` (gained 0, lost 1). The fusion primary does not exceed the
original router's all-input accuracy, and absolute recall stays low. The 94
viewer failures are size-dependent, so the evaluated subset is not a
representative benchmark sample. See `fusion_validation/PROGRESS.md` for the
completion record and `fusion_validation/REPORT.md` for the generated report.

## Reproduction on Windows

```powershell
.venv/Scripts/python.exe research/ljz-transfer/prepare_runtime.py
.venv/Scripts/python.exe research/ljz-transfer/test_fusion_validation.py
.venv/Scripts/python.exe research/ljz-transfer/optimize_fusion.py download
.venv/Scripts/python.exe research/ljz-transfer/optimize_fusion.py infer
.venv/Scripts/python.exe research/ljz-transfer/optimize_fusion.py report
.venv/Scripts/python.exe research/ljz-transfer/predict_fusion.py tests/fixtures/real_imagenet_sample.png
```

`freeze` was run once before downloads. It refuses to overwrite the protocol.
Download and inference resume from caches; rerunning them is not independent
replication. `infer` can consume download progress while acquisition continues;
rerun after download completion to process the remaining images. Reports state
whether the planned download completed. A new independent experiment needs its
own protocol and untouched data rather than overwriting this one.

## Compatibility fixes and checks

- Canonicalize copied Python source line endings to LF before comparing pinned
  source hashes. Model hashes still require exact equality.
- Evidence audit keeps decisions and structure exact while allowing `1e-12`
  float tolerance. Observed platform-only audit difference was `1.11e-16`;
  all 2,988 frozen decisions agree. This does not fix real-model fixture drift.
- Adaptation tests: 12 pass. System integration-contract tests: 14 pass.
  Input-policy tests: 2 pass. New protocol/statistical checks: 4 pass.
- Existing BigGAN fixture is missed by the frozen conservative fusion candidate;
  retained as a smoke-test failure boundary, not used to retune the policy.

See `fusion_validation/REPORT.md`, `summary.json`, `protocol.json`, per-image
`predictions.json`, exclusions, environment and source/model hashes for results.
