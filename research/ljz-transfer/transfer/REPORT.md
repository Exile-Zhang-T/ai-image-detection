# Frozen adaptation transfer test — 2026-11-24

Dataset: https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset
The publisher describes Midjourney, DALL-E and Stable Diffusion images versus real images. Per-image generator and original real-source provenance are unavailable in the tested schema. These publisher labels have not been independently adjudicated.

Repository commit: 263588f33227357c4a035dce72548333b7f08465. Dataset immutable revision, file SHA-256 and exact row indices are recorded in protocol.json. Random seed 20261127 selected 100 fake and 100 real rows from the official test parquet. Source labels 0=fake, 1=real were converted to internal 1=AI, 0=real.

Candidate remained frozen from the preceding Mirage development experiment: RGB, maximum side 2048 with Lanczos, PNG intermediate, modern probe, threshold 0.01372787427365626. No fitting or threshold selection used this dataset. CPU/offline inference completed for all 200 images. All image-byte hashes are unique, with no exact-byte match to the prior 160 Mirage samples. Perceptual overlap and original training overlap remain unverified.

| Metric | Original routed system | Frozen candidate |
|---|---:|---:|
| Correct / 200 | 115 | 157 |
| End-to-end accuracy | 57.5% | 78.5% |
| AI detected / 100 | 60 | 92 |
| Real false positives / 100 | 44 | 35 |
| Abstentions | 7 | 0 |
| Input failures | 0 | 0 |

Original decisions: real class 55 correct, 44 false positives, 1 abstention; AI class 60 correct, 34 misses, 6 abstentions. Candidate decisions: real class 65 correct and 35 false positives; AI class 92 correct and 8 misses. Abstentions count as unresolved in end-to-end accuracy. Original decided-only accuracy is 115/193 = 59.59%.

Applying the same resizing policy to the original router produces identical decisions. Its routes are legacy 193, unknown 7 and modern 0. Modern branch AUROC is 0.8712; legacy branch AUROC is 0.6653.

Paired comparison gives 64 improvements and 22 regressions. Accuracy gain is 21 percentage points, with a 5,000-replicate class-stratified image bootstrap 95% interval of +12.5 to +29 points. Exact paired binomial/McNemar p=0.00000654. Statistics are exploratory and do not account for unknown source/generator clusters.

The frozen adaptation improves the sampled second dataset, while the 35% real-image false-positive rate remains high. The prior Mirage result was 80% accuracy and 20% false positives. This transfer check supports improved detection, with continuing threshold sensitivity across datasets. A low-false-alarm deployment claim is unsupported.

Artifacts: protocol.json, predictions.json, summary.json, comparison.json, source.json. Reproduction script: ../local_second_eval.py. Outputs accompany this research PR.


Local review revision: see [review response](../review/REPORT.md) for labeled baseline intervals, ablations, Wilson intervals and development-FPR profiles.
