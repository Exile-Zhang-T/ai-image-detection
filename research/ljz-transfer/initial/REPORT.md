# Local external evaluation — 2026-11-24

Repository commit: 263588f33227357c4a035dce72548333b7f08465.
Dataset: https://huggingface.co/datasets/Yunncheng/Mirage-Test
The immutable dataset revision and exact sample list are in protocol.json.

CPU inference in an isolated Python 3.12 environment. Dependencies are recorded in environment.txt. The repository reference model-runner integration test passed (one test). No training, threshold fitting or calibration was performed on these samples.

## Sampling and coverage

Seed 20261124. Randomly selected 10 real and 10 fake images from each of Animal, Human, Object and Scene, before inference. This is an 80-image stratified pilot, excluding Anime. No Mirage references were found in repository documentation/research, but raw training-image overlap was not independently audited.

27/80 inputs were rejected by the existing 16 MP input limit, all real images. Successful inference covered 13 real and 40 fake images. These exclusions materially bias the evaluated population. No automatic resizing was applied.

## Results on 53 accepted inputs

| Method | AUROC | AI detection rate at frozen threshold | Real false-positive rate |
|---|---:|---:|---:|
| Legacy branch | 0.3288 | 14/40 = 35% | 8/13 = 61.54% |
| Modern branch | 0.8385 | 0/40 = 0% | 0/13 = 0% |

The routed system selected legacy for 51 images and abstained on 2 real images. It selected modern for zero images. Among 40 fake images, 14 were detected and 26 missed. Among 13 accepted real images, 7 were false positives, 4 correct and 2 abstentions. False-positive rate among decided real images was 7/11 = 63.64%; among accepted real images it was 7/13 = 53.85%. End-to-end decisions were produced for 51/80 inputs, or 63.75%.

## Interpretation and follow-up

The current route fails to exploit the modern branch's better ranking in this pilot. The modern threshold also transfers poorly. Priorities are a validated high-resolution input policy, routing comparisons and target-domain threshold calibration using separate development data, followed by a fresh held-out test. Small accepted real-image count prevents a credible 1%-FPR claim. These pilot results do not estimate the full Mirage benchmark.

Reproduce using local_external_eval.py and the pinned protocol manifest. The script resolves the dataset revision at startup; for an exact future rerun set revision to the recorded protocol value and reuse its sample list. Per-image predictions, errors and SHA-256 values are in predictions.json. Downloads are in .cache/huggingface. Artifacts accompany this research PR.
