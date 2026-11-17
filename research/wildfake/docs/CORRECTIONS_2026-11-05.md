# Corrections - 2026-11-05

## Strict leave-one-real-source-out

The original `lorso` branch in `scripts/eval_wildfake.py` used:

```python
train_mask = (y[tr] == 1) | (groups[tr] != heldout)
val_mask = (y[va] == 1) | (groups[va] != heldout)
```

Because this evaluator uses `1=fake` and `0=real`, those expressions retained
the named held-out real source during fitting and validation. That invalidates the
old LORSO result of 0.967-0.986.

The corrected implementation uses `real_source_masks()` and has a regression
test covering the convention. Five-seed strict LORSO results are:

| Held-out source | AUROC | TPR at 1% FPR |
|---|---:|---:|
| AFHQ | 0.9408 +/- 0.0056 | 0.6460 +/- 0.0315 |
| CelebA-HQ | 0.9397 +/- 0.0053 | 0.5648 +/- 0.0803 |
| Church | 0.9419 +/- 0.0082 | 0.5498 +/- 0.0575 |
| FFHQ | 0.9029 +/- 0.0107 | 0.4315 +/- 0.0572 |
| ImageNet | 0.7580 +/- 0.0172 | 0.1065 +/- 0.0637 |
| LAION-5B | 0.5794 +/- 0.0123 | 0.0228 +/- 0.0103 |

Authoritative corrected result:
`../results/wildfake_lorso_corrected_5seed.json`.

## Source-matched control interpretation

The nearest-real-source map is estimated from training real features and the
unlabeled held-out fake features. It is therefore target-informed and is not a
strict leave-one-generator-out deployment protocol. Plain LOGO remains the
strict estimate; matched-source rows are diagnostic controls.

## Diffusion residual split

The diffusion pilot has two rows per `group x condition`, so three-way cell
splits left no fake examples in training. The corrected evaluator splits within
each generator while preserving its condition mix.
