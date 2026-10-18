# Verification and Controls

Run:

```bash
.venv/bin/python scripts/verify_pipeline.py
.venv/bin/python scripts/paired_bootstrap.py
```

## 1. Pipeline checks (19/19 pass)

| check | result |
|---|---|
| AUROC: sklearn vs independent rank implementation | 0.760950 vs 0.760950 |
| metric wrapper agrees with sklearn | pass |
| cached features finite (3 caches) | pass |
| labels align with features (3 caches) | pass |
| train/val/test disjoint for seeds 0-4 | pass |
| label-shuffle control (20 shuffles) | mean AUROC **0.494** |
| real-vs-real negative control | held-out AUROC **0.481** |
| CLIP determinism (same input twice) | max diff 0 |
| CLIP batch-size invariance (4 vs 12) | max diff 9.5e-7 |
| spectral peak at a known synthetic frequency | 0.701 vs expected 0.700 of Nyquist |
| spectral feature length and finiteness | (68,), finite |

The two negative controls are the important ones. Shuffling labels destroys the
signal (0.494), and an arbitrary split of real images does not generalise (0.481), so
the pipeline is not leaking test information through the split or the feature cache.

Two issues were found and fixed during verification:

- `binary_metrics` silently assumed probability inputs; the contract is now documented
  and the test passes probabilities rather than arbitrary scores.
- The spectral sanity test initially failed because it omitted the Hann window used by
  the production pipeline. The test, not the pipeline, was wrong.

## 2. Paired bootstrap on the layer comparison

Same test samples, two systems, 800 bootstrap resamples per seed; the table reports the
mean over 5 seeds. The p-value is the mean per-seed fraction of bootstrap differences
<= 0, so it is indicative rather than a formal combined test.

| comparison | target | dAUROC | 95% CI | p(<=0) |
|---|---|---|---|---|
| L10 - L8 | ADM | +0.010 | [-0.000, 0.020] | 0.400 |
| L10 - L8 | GLIDE | **+0.041** | [0.032, 0.049] | **0.000** |
| L12 - L10 | ADM | **-0.033** | [-0.044, -0.023] | 0.976 |
| L12 - L10 | GLIDE | -0.008 | [-0.014, -0.001] | 0.797 |

Interpretation:

- Layer 10 beats layer 8 **significantly on GLIDE**, but the ADM difference is within
  noise.
- Layer 10 beats layer 12 **significantly on ADM** (-0.033 for L12), and marginally on
  GLIDE.

So "layer 10 is the best" is supported, but not uniformly: the ADM gain over layer 8 is
not statistically established. The report should say "layers 10-11 form a plateau" and
avoid claiming a precise optimum.

## 3. Remaining gaps

- The GenImage experiments use one shard per generator. Re-running with more shards
  would tighten the confidence intervals.
- The CNNDetection cross-model subset has 100 images per class, so its cross-domain
  folds are noisy.
- The paired test above covers the layer comparison only. The fusion and PCA gains
  should receive the same treatment before being reported as significant.
