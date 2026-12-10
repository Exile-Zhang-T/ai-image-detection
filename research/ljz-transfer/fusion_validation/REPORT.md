# Frozen fusion validation — 2026-11-24

Selected on historical development data: **logit50**; conservative threshold **0.5924237173**.

Fresh Windows CPU inference: 450 successful images (184 real / 266 AI), 0 inference errors. Predeclared 600 offsets; 150 exclusions/download failures.
Download complete: True; attempted 600/600 offsets; 94 download failures. Missing images can create selection bias; this is not full-benchmark performance.

| Policy | Accuracy | AI TPR | Real FPR | FPR Wilson 95% |
|---|---:|---:|---:|---|
| original_router | 63.78% | 51.50% | 8.70% | 5.42%–13.66% |
| pr28_primary | 54.00% | 23.31% | 1.63% | 0.56%–4.68% |
| pr28_empirical | 55.78% | 27.82% | 3.80% | 1.85%–7.64% |
| legacy_conservative | 49.33% | 14.66% | 0.54% | 0.10%–3.01% |
| modern_conservative | 55.78% | 27.82% | 3.80% | 1.85%–7.64% |
| logit50_conservative | 60.00% | 33.08% | 1.09% | 0.30%–3.88% |
| logit50_empirical | 63.56% | 41.35% | 4.35% | 2.22%–8.34% |

## Paired comparison to PR #28 conservative profile

- FPR difference: -0.54 percentage points; image-bootstrap 95% interval [-1.63, +0.00]. Gained 0, lost 1 positive decisions.
- TPR difference: +9.77 percentage points; image-bootstrap 95% interval [+5.64, +14.29]. Gained 31, lost 5 positive decisions.

These intervals are conditional on available images and ignore source/generator dependence. They do not establish population-level improvement.

## Limits

- Historical macOS scores are development data; fresh Windows CPU scores may drift.
- Same benchmark new samples, not unseen dataset or generator guarantee.
- Viewer API is not revision-addressable; current repository SHA checked before/after download.
- Calibration source dependence invalidates a universal IID FPR guarantee.
- All results are diagnostic after this single frozen test; no test retuning.
- Baseline abstentions count as incorrect in all-input accuracy. Report failures separately; no missing rows silently counted as successful.
- Unlike the original PR28 profiles, this candidate uses historical CommunityForensics labels for development. It is target-benchmark adaptation, not a new zero-shot cross-dataset improvement. Same-calibration legacy/modern controls are reported to separate fusion from calibration changes.
- Alternative candidates are sensitivity diagnostics only; the primary was selected before new data access. No production policy is changed.
- Per-source/model rates, including sparse groups, are in summary.json; downloaded bytes remain in the ignored cache.
