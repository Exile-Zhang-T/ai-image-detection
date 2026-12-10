# Classifier-level MoE Decision Memo

Status: final for the implemented experiment. The reliability features use explicit spectral proxies because the public raw-image stream could not be completed at usable bandwidth. The five-seed and external tests are complete.

## Decision

Decision: **KEEP_CLIP_ONLY**.

The residual gate, global weight, score stacker, fixed fusion, and joint classifier do not provide a stable improvement over CLIP-only under the fixed low-false-alarm criterion. DINOv2 is too unreliable on the modern and external domains to justify the added routing complexity.

## Evidence

| Candidate | Macro AUROC | Macro TPR at 1% FPR | Final disposition |
|---|---:|---:|---|
| CLIP only, five-seed mean | 0.7161 ± 0.0158 | 0.1196 ± 0.0378 | Kept |
| Global weight, five-seed mean | 0.6784 ± 0.0306 | 0.0678 ± 0.0355 | Rejected |
| Residual gate, five-seed mean | 0.6965 ± 0.0316 | 0.0908 ± 0.0483 | Rejected |

The residual gate beats CLIP on macro TPR in only one of five seeds. Its mean macro TPR is `2.87` percentage points lower than CLIP.

The predeclared abstention contract, at a maximum `25%` answered-set error and minimum `80%` coverage, has no satisfying threshold on the calibration fold for either the global weight or score-only gate.

## External tests

All test sets were opened only after the proxy gate and score-only gate were frozen.

| Test | CLIP AUROC / TPR@1% | Gate AUROC / TPR@1% | Outcome |
|---|---:|---:|---|
| WildFake test | 0.8549 / 0.2442 | 0.8852 / 0.2242 | AUROC higher, low-FPR TPR lower |
| OpenFake core test | 0.9356 / 0.5764 | 0.8634 / 0.4154 | Worse |
| OpenFake Reddit | 0.8685 / 0.4422 | 0.7767 / 0.2627 | Worse |
| CIFAKE clean test | 0.7647 / 0.1027 | 0.5341 / 0.0434 | Worse |
| Synthbuster+ | 0.8037 / 0.2558 | 0.7086 / 0.1912 | Worse |
| StyleGAN3 | 0.5701 / 0.0210 | 0.5290 / 0.0148 | Worse |

The gate cannot be promoted while CLIP-only is stronger on five of six external low-FPR tests.

## Candidate disposition

| ID | Disposition |
|---|---|
| `clip_only` | Implemented baseline |
| `dino_only` | Implemented baseline |
| `fixed_mean` | Implemented baseline |
| `feature_concat` | Implemented control |
| `global_weight` | Implemented and rejected against CLIP |
| `score_stacker` | Implemented and rejected against global weight |
| `residual_logistic` | Implemented and rejected |
| `residual_mlp` | NOT_RUN; logistic gate did not clear simplicity gate |
| `soft_classifier_mixture` | NOT_RUN; no third validated expert |
| `hard_domain_router` | PRIOR_EVIDENCE_ONLY |
| `resolution_override_router` | PRIOR_EVIDENCE_ONLY |
| `size_only_router` | DIAGNOSTIC_ONLY |
| `joint_domain_balanced` | Implemented and rejected |
| `supervised_content_hard_gate` | PRIOR_EVIDENCE_ONLY |
| `supervised_content_soft_gate` | PRIOR_EVIDENCE_ONLY |
| `semantic_content_hard_gate` | PRIOR_EVIDENCE_ONLY |
| `semantic_content_soft_gate` | PRIOR_EVIDENCE_ONLY |

## Limitations

- The reliability features are spectral proxies, not the exact pixel Laplacian and JPEG-grid metrics described in the original plan.
- OpenFake core-validation is omitted from proxy gate fitting because the spectral proxy cache covers core_train only.
- The backbone expert used in the proxy experiments is DINOv2 patch standard deviation, not the mean-token branch used by the deployed legacy detector.
- These limitations weaken any positive claim. They do not support a stronger negative claim than “KEEP_CLIP_ONLY in the tested setup.”
