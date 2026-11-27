# Frozen cross-dataset generalization — 2026-11-24

Research evidence only. No merge or production threshold change. Windows discrepancy testing is deferred at the user’s request.

## Protocol

Dataset: [OwensLab/CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/tree/7d4a74a88d2cac93b513c0853bf92c260eaceea0). Pinned revision `7d4a74a88d2cac93b513c0853bf92c260eaceea0`. Twelve equal-spaced shard clusters were selected before scoring; all rows were attempted and exact byte duplicates excluded. This is a systematic cluster sample, not the full benchmark or a random representative sample. Publisher labels are used (0 real, 1 AI). Non-commercial research/educational use.

All four policies use the same experimental RGB / longest-side-2048 Lanczos input. The primary and empirical profiles were frozen on a different dataset before this evaluation. No CommunityForensics labels or scores selected branches, thresholds, calibration, or preprocessing. The old Mirage threshold is a historical comparator. Original router may abstain; abstentions count as incorrect in overall accuracy.

Processed 1494 / 1494 unique attempted images: 788 real and 706 AI. Failures: 0. Exact-byte overlaps with 1160 previously recorded external/adaptation hashes: 0. This does not verify perceptual or original model-training overlap.

## Overall

| Frozen policy | Accuracy | AI TPR | Real FPR (Wilson 95%) | Abstentions |
|---|---:|---:|---:|---:|
| Original router, same resize | 72.49% | 56.23% | 7.11% (5.51%–9.12%) | 74 |
| Mirage BA threshold | 69.41% | 71.25% | 32.23% (29.06%–35.58%) | 0 |
| Other-source empirical 5% profile | 65.53% | 30.88% | 3.43% (2.37%–4.94%) | 0 |
| Other-source conservative primary | 63.32% | 25.35% | 2.66% (1.75%–4.04%) | 0 |

Modern AUROC: 0.7707; legacy AUROC: 0.8689.

## Fixed branch ablations

These use thresholds already stored in the original artifacts; they were not selected on this dataset.

| Branch | Artifact threshold | Accuracy | Real FPR | AI TPR |
|---|---:|---:|---:|---:|
| legacy | 0.86056007 | 76.57% | 7.99% | 59.35% |
| modern | 0.89914243 | 56.09% | 0.00% | 7.08% |

## Paired real-source strata

The source field denotes the real dataset paired with each generator; it is not independent provenance verification. Class counts and per-class rates matter more than raw accuracy in these imbalanced strata.

| Paired source | Real | AI | Primary FPR | Primary TPR | Modern AUROC |
|---|---:|---:|---:|---:|---:|
| LAION | 491 | 580 | 4.28% | 30.52% | 0.7821195308659317 |
| RAISE | 294 | 4 | 0.00% | 25.00% | 0.9761904761904762 |
| coco | 3 | 122 | 0.00% | 0.82% | 0.44808743169398907 |

## Publisher model-name strata

Model-name groups with only real images provide no generator detection evidence.

| Model-name group | Real | AI | Primary TPR |
|---|---:|---:|---:|
| DFGAN | 3 | 122 | 0.82% |
| Dalle3 | 0 | 126 | 46.83% |
| FLUX-dev | 0 | 125 | 36.00% |
| FLUX-schnell | 124 | 0 | N/A |
| Firefly_Image2 | 124 | 0 | N/A |
| Firefly_Image3 | 123 | 79 | 30.38% |
| IdeogramV1 | 120 | 0 | N/A |
| IdeogramV2 | 0 | 126 | 14.29% |
| LCM_lora_sdv15 | 126 | 0 | N/A |
| LCM_lora_sdxl | 126 | 0 | N/A |
| MidjourneyV6_1 | 0 | 124 | 25.00% |
| stable_cascade | 42 | 4 | 25.00% |

## Decision and next optimization scope

The frozen modern-only profiles reduce observed false positives, but lose substantial AI recall versus the original router. Do not replace the default system on this evidence. Legacy AUROC exceeds modern AUROC on this sample, reversing the earlier external-dataset ranking; branch utility is distribution dependent.

The primary profile detects only 1/122 DFGAN images and 18/126 IdeogramV2 images. Overall low FPR is partly driven by 294 RAISE real images with no false positives: LAION alone has 21/491 false positives (4.28%). COCO has only 3 real images, and stable_cascade only 4 AI images; these cannot support stable source-specific claims. No FFHQ coverage was obtained in this sample.

Next experiments should use a separately declared development set spanning legacy GAN and modern generators, with real-source grouping, to compare branch selection or fusion under a fixed FPR budget. Keep this evaluation as an observed diagnostic set; reserve another untouched test for any new candidate. A source-specific configuration can be offered only where independently validated; no universal low-FPR promise is justified.

## Interpretation limits

Primary shard-cluster bootstrap sensitivity range (2,000 resamples): FPR 0.89%–4.41%; TPR 13.09%–37.86%. Wilson intervals assume independent image outcomes; shared source and generator clusters can invalidate that assumption. Twelve systematically selected clusters are insufficient for a representative population confidence claim. Bootstrap ranges are diagnostic, not a correction for biased sampling.

A 5% adaptation target is not a universal FPR guarantee. Low false positives with low AI detection is a tradeoff, not successful universal detection. Do not adjust thresholds on this test and call the resulting numbers independent validation. Future optimization requires separate development data and another untouched test set. Training-data contamination and pretrained-backbone overlap remain unverified.

## Reproduction and artifacts

See ../REPRODUCE.md. Run `run_generalization.py`, then `analyze_generalization.py` from this research directory. The inference runner requires isolated PR #26 compatibility runtime and cached backbone/model artifacts. `protocol.json` contains frozen profiles and selected shards; `predictions.json` contains per-image scores, labels, source metadata and SHA-256; `summary.json` contains all policy metrics; `audit.json` contains overlap, error and cluster sensitivity checks. `provenance.json` contains SHA-256 verification for all 12 parquet files, code/model hashes and package versions. The 1,506 source rows yielded 1,494 unique images and 12 excluded exact duplicates. No dataset images are intended for Git upload.
