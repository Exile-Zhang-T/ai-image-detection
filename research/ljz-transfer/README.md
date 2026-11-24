# Target-domain adaptation and external transfer pilot

Owner: `lijz0128`. Evaluated code: `263588f33227357c4a035dce72548333b7f08465`.

The existing router selected the legacy branch on almost every sampled external image. A fixed modern-branch policy, aspect-preserving RGB resize to a maximum side of 2048, and a Mirage-development threshold improved held-out detection.

The frozen candidate threshold is **0.01372787427365626**. It maximizes balanced accuracy on 80 labeled Mirage development images. This policy is intended for experimental target-domain use. The production router and artifacts retain their existing configuration.

| Evaluation | Original routing with same resize | Candidate | Candidate real FPR |
|---|---:|---:|---:|
| Mirage held-out, 80 images | 52.5% accuracy | 80% | 20% |
| Second dataset, 200 images | 57.5% accuracy | 78.5% | 35% |

Accuracy includes all sampled inputs and counts abstentions as unresolved. The second test reused the Mirage threshold without fitting. Its AI recall was 92%, compared with 60% for the original system. The high false-positive rates require further work before a low-false-alarm deployment.

## Evidence

- [Mirage report](mirage/REPORT.md), [frozen candidate](mirage/frozen_candidate.json), [manifest](mirage/protocol.json), [held-out outputs](mirage/test.json).
- [Second-dataset report](transfer/REPORT.md), [manifest](transfer/protocol.json), [outputs](transfer/predictions.json), [paired comparison](transfer/comparison.json).
- [Initial diagnostic report](initial/REPORT.md) and [environment](initial/environment.txt).

Dataset labels come from their publishers. Exact image-byte overlap checks passed between sampled development and test sets. Perceptual overlap, training overlap and unknown source clustering remain limitations. Full dataset performance is unmeasured.

## Reproduction

Use a disposable checkout of the evaluated commit plus this evidence directory, Python 3.12 and the versions in `initial/environment.txt`. Install the dependencies into an isolated environment. Scripts use the repository model artifacts and `.cache/huggingface`. They write output JSON and temporary input images inside this directory. Downloads require network access.

1. Run `python research/ljz-transfer/local_external_eval.py` to reproduce the initial diagnostic and populate official backbone caches.
2. In the disposable checkout, move `mirage/dev.json` and `mirage/test.json` aside, preserving `mirage/protocol.json`, then run `python research/ljz-transfer/local_optimize.py`. It resumes existing per-image records, so moving those two files is required for fresh inference. It freezes the development threshold before evaluating test images.
3. Download the pinned second test parquet into the same HF cache using `transfer/source.json` (dataset, revision and parquet filename) and `huggingface_hub.hf_hub_download`. Move `transfer/predictions.json` aside, then run `python research/ljz-transfer/local_second_eval.py`. This stage runs offline and loads the frozen Mirage threshold.

The second dataset is `julienlucas/midjourney-dalle-sd-dataset`. Its source labels are 0=fake and 1=real; evaluation converts these to 1=AI and 0=real. The reports include image-level exploratory paired statistics; no generator-cluster significance is claimed.

## Review requested

Confirm evaluation protocol, label mapping, threshold selection, input policy and the appropriate target-domain scope. Compare against routing alternatives on separate development data before deciding whether to integrate any candidate into the production system.
