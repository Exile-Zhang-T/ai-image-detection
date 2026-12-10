# JT review response — follow-up evidence

PR #28 remains unmerged. This revision supplies research evidence for review. Analysis reuses the previously inspected test outputs; it is a post-review diagnostic, not a new untouched evaluation.

## 1. Baseline confidence intervals

mirage/summary.json now names original_raw and resize_router separately. Candidate accuracy is 64/80; the raw baseline is 23/80 and the resized baseline is 42/80. Both paired intervals and their random seeds are recorded. The generating script also explicitly names its raw-baseline interval.

## 2. TargetProfile operating points

Reused the complete PR #26 adaptation module verbatim at b6ffd1ed92c4beb48be46be8ad103ec680a1963d as review/pr26_adaptation.py. Branch selection, positive-slope Platt fitting and target-FPR quantiles use only the original 80-image Mirage development set (40 real, 40 fake). Available candidates are legacy_fusion and modern_clip; legacy_clip scores were not stored. All profiles select modern_clip.

The 5% development FPR budget is the primary exploratory operating point, chosen to follow JT’s practical-budget recommendation before recalculation. 1% and 10% are sensitivity analyses. No operating point is approved for deployment.

| Dataset / publisher-label sampling scope | Development FPR budget | TPR | Actual FPR | FPR Wilson 95% interval |
|---|---:|---:|---:|---|
| Mirage; 40 real / 40 fake; content-stratified; publisher labels | 1% | 37.5% | 0.0% | 0.0%–8.8% |
| Mirage; 40 real / 40 fake; content-stratified; publisher labels | 5% | 65.0% | 15.0% | 7.1%–29.1% |
| Mirage; 40 real / 40 fake; content-stratified; publisher labels | 10% | 70.0% | 15.0% | 7.1%–29.1% |
| Transfer; 100 real / 100 fake; no generator/source stratification; publisher labels | 1% | 59.0% | 11.0% | 6.3%–18.6% |
| Transfer; 100 real / 100 fake; no generator/source stratification; publisher labels | 5% | 78.0% | 21.0% | 14.2%–30.0% |
| Transfer; 100 real / 100 fake; no generator/source stratification; publisher labels | 10% | 82.0% | 24.0% | 16.7%–33.2% |

Zero errors among 40 real images still permits approximately 8.8% population FPR at the Wilson upper bound. The primary 5% profile misses its budget on both inspected tests. More target-domain real calibration data and a fresh validation population are needed. Platt fitting uses balanced development prevalence; its probabilities do not establish calibration at deployment prevalence.

## 3. Matched-input ablations and coverage

| Dataset / provenance | Method | All-input accuracy | Coverage | Decided accuracy | Selective risk | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Mirage; publisher labels; content strata | original_raw | 28.7% | 66.2% | 43.4% | 56.6% | 32.5% | 10.0% |
| Mirage; publisher labels; content strata | resize_router | 52.5% | 98.8% | 53.2% | 46.8% | 32.5% | 27.5% |
| Mirage; publisher labels; content strata | resize_fixed_legacy_default | 51.2% | 100.0% | 51.2% | 48.8% | 32.5% | 30.0% |
| Mirage; publisher labels; content strata | resize_fixed_modern_default | 53.8% | 100.0% | 53.8% | 46.2% | 7.5% | 0.0% |
| Mirage; publisher labels; content strata | resize_modern_balanced_dev | 80.0% | 100.0% | 80.0% | 20.0% | 80.0% | 20.0% |
| Transfer; publisher labels; unstratified generator/source | original_raw | 57.5% | 96.5% | 59.6% | 40.4% | 60.0% | 44.0% |
| Transfer; publisher labels; unstratified generator/source | resize_router | 57.5% | 96.5% | 59.6% | 40.4% | 60.0% | 44.0% |
| Transfer; publisher labels; unstratified generator/source | resize_fixed_legacy_default | 58.5% | 100.0% | 58.5% | 41.5% | 62.0% | 45.0% |
| Transfer; publisher labels; unstratified generator/source | resize_fixed_modern_default | 56.5% | 100.0% | 56.5% | 43.5% | 14.0% | 1.0% |
| Transfer; publisher labels; unstratified generator/source | resize_modern_balanced_dev | 78.5% | 100.0% | 78.5% | 21.5% | 92.0% | 35.0% |

FPR and TPR denominators include all sampled class members; input errors and abstentions remain unresolved. Decided accuracy and selective risk exclude unresolved inputs. metrics.json includes Wilson intervals for accuracy, TPR and FPR.

## 4. Curves and oracle diagnostic

operating_curves.png and curves.json contain threshold-versus-FPR/TPR and coverage-risk traces. The abstention trace ranks distance from the 5% profile’s calibrated decision threshold. It is a descriptive sensitivity curve with no selected production margin. Test-derived ROC points below are oracle diagnostics; deployed thresholds remain development-derived.

| Dataset | FPR ceiling | Maximum empirical TPR | Interpolated TPR |
|---|---:|---:|---:|
| Mirage | 1% | 37.5% | 37.5% |
| Mirage | 5% | 52.5% | 52.5% |
| Mirage | 10% | 57.5% | 57.5% |
| Transfer | 1% | 17.0% | 17.0% |
| Transfer | 5% | 51.0% | 51.0% |
| Transfer | 10% | 56.0% | 56.0% |

## 5. Input policy and regression coverage

The 2048px policy is an opt-in research preprocessor. Production adoption is undecided. input_policy.py preserves aspect ratio, converts RGB and writes PNG while retaining Pillow decompression-bomb protections. Both experimental inference scripts now call this helper. The two regression tests exercise an 18 MP image rejected by the production validator, accepted after normalization at 2048×1024, plus a small-image pixel-preservation case. They test input handling, not model accuracy.

## 6. Reproduce and remaining validation

Run `.venv/bin/python research/ljz-transfer/review/analyze.py` and `.venv/bin/python research/ljz-transfer/review/test_input_policy.py` from repository root. Analysis uses stored raw scores and performs no downloads. All original per-image outputs remain available.

The PR #26 module snapshot records a dependency for local compatibility review. Serving integration and a fresh 400-image holdout are now recorded in ../profile_validation/REPORT.md; frozen cross-source evaluation is in ../generalization/REPORT.md. Production approval remains pending. The old test sets have now been inspected and must not serve as fresh validation for future tuned policies.
