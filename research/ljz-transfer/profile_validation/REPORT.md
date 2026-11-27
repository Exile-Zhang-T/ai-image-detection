# TargetProfile validation evidence — 2026-11-24

The local integration combines base 263588f33227357c4a035dce72548333b7f08465 with PR #26 adaptation, system, CLI and related tests from b6ffd1ed92c4beb48be46be8ad103ec680a1963d. No merge or production update was performed.

## Predeclared experiment

Used the pinned second dataset test parquet already downloaded locally. Excluded all 200 previously evaluated image hashes and deduplicated before splitting. Seed 20261128 assigned 200 real + 200 fake images to adaptation and another 200 real + 200 fake to a fresh holdout. Both sets have zero exact-byte overlap. Generator/source grouping and perceptual/training overlap remain unverified. Publisher labels are used. This repurposes unused rows of the public test split into a local adaptation/holdout protocol.

Applied the existing experimental RGB / longest-side-2048 policy. PR #26 selected modern_clip from modern_clip and legacy_fusion using adaptation AUROC, fitted Platt parameters on adaptation labels and generated a 5% empirical-FPR profile. A primary conservative profile uses the 196th ascending score among 200 adaptation real images, selected before test evaluation using the binomial order-statistic rule. Threshold is 0.2906119996108207.

The order-statistic calculation reaches 97.36% nominal confidence for a fixed scoring rule and IID same-population reals. Branch selection also used adaptation data, and unknown source clustering may violate IID, so this is an exploratory conservative policy rather than a certified population guarantee. Neither test labels nor test scores selected the thresholds.

## Fresh holdout results

| Policy | Real false positives / 200 | FPR, Wilson 95% CI | AI detected / 200 | TPR | Accuracy |
|---|---:|---|---:|---:|---:|
| Old Mirage threshold | 72 | 36%, 29.7–42.9% | 175 | 87.5% | 75.75% |
| PR #26 empirical 5% adaptation quantile | 9 | 4.5%, 2.4–8.3% | 99 | 49.5% | 72.5% |
| Conservative primary profile | 6 | 3%, 1.4–6.4% | 85 | 42.5% | 69.75% |

All 400 holdout images were processed through SystemDetector.predict with target_profile. No abstentions or runtime failures. Platt ECE on this balanced holdout is 0.04649. It does not establish probability calibration for other deployment prevalences.

The primary profile trades sensitivity for fewer false positives. Observed FPR is below 5%, but its interval extends above 5%. Larger independent real-image validation is required for a stable low-FPR claim. This is same-dataset target adaptation with new labels, not zero-shot transfer.

## Integration verification

- PR #26 target adaptation unit tests: 12 passed.
- PR #26 SystemDetector tests: 14 passed.
- Existing experimental input-policy regression tests: 2 passed.
- All 400 holdout decisions match the frozen profile threshold rule.
- Actual predict_system.py --target-profile invocation on the final normalized holdout image matched the saved API decision and score within 1e-6.
- Original source arrays and artifacts were kept in the main checkout; modified serving code is isolated in the isolated .runtime prepared by prepare_runtime.py.

Artifacts include protocol.json, adaptation.json, test.json, empirical_profile.json, primary_profile.json, tolerance_rule.json, summary.json and cli_check.json. See ../REPRODUCE.md; run ../run_profile_validation.py for offline reproduction with the pinned parquet and official backbone cache. The local integration files must match the two revisions above.

## Remaining limits

Windows execution is unavailable in this local macOS environment. A larger unrelated dataset, verified source-level splits, and matched deployment prevalence remain external/generalization validation tasks. The prototype is ready for teammate review as evidence of a workable target-domain low-FPR tradeoff, with the stated uncertainty.
