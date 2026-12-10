# AI-Generated Image Detection

Final project for **MAIE5421 / ARIN5201 Computer Vision (Fall 2026), Topic 6**.

The question is not "can we build a detector". It is "what is the benchmark
actually measuring?" We audited two public benchmarks, controlled four sources of
artefact, replicated every result on three independent data shards, and kept the
negative results.

**Short answer:** much of what looks like cross-generator generalisation is
benchmark construction. A frozen CLIP representation does learn genuine,
class-generalizable evidence, but fine-grained architecture conclusions are
unstable unless shard-level uncertainty is reported.

## Deliverables

| Item | File |
|---|---|
| 6-page CVPR-style report | [`paper/main.pdf`](paper/main.pdf) |
| 13-slide presentation (v5) | [`presentation/out/CV_AI_Image_Detection_Talk_v5.pptx`](presentation/out/CV_AI_Image_Detection_Talk_v5.pptx) |
| Presentation script and Q&A (v5) | [`presentation/CV_Team17_Presentation_Script_and_QA_v5.md`](presentation/CV_Team17_Presentation_Script_and_QA_v5.md) |
| Speaker cue cards (v5) | [`presentation/CV_Team17_Cue_Cards_v5.md`](presentation/CV_Team17_Cue_Cards_v5.md) |
| Presentation script PDF (v5) | [`presentation/out/CV_Team17_Presentation_Script_and_QA_v5.pdf`](presentation/out/CV_Team17_Presentation_Script_and_QA_v5.pdf) |
| Pre run of show (timing/Q&A/checklist) | [`presentation/PRE_RUN_OF_SHOW.md`](presentation/PRE_RUN_OF_SHOW.md) |
| Presentation PDF backup (v5) | [`presentation/out/CV_AI_Image_Detection_Talk_v5.pdf`](presentation/out/CV_AI_Image_Detection_Talk_v5.pdf) |
| Experiment log | [`docs/results-2026-10-18.md`](docs/results-2026-10-18.md) |
| Verification record | [`docs/verification.md`](docs/verification.md) |
| Theory notes | [`docs/theory.md`](docs/theory.md) |
| Literature survey (114 papers) | [`docs/literature-survey.md`](docs/literature-survey.md) |
| Final results and claim boundary | [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md) |
| Independent external tests | [`docs/EXTERNAL_TESTS.md`](docs/EXTERNAL_TESTS.md) |
| Routed system kernel | [`docs/SYSTEM_KERNEL.md`](docs/SYSTEM_KERNEL.md) |
| Modern-generator branch | [`docs/MODERN_BRANCH.md`](docs/MODERN_BRANCH.md) |
| Secondary Synthbuster+ check | [`docs/SYNTHBUSTER_SECONDARY.md`](docs/SYNTHBUSTER_SECONDARY.md) |
| CLIP + DINOv2 local audit | [`docs/CLIP_DINO_LOCAL_AUDIT.md`](docs/CLIP_DINO_LOCAL_AUDIT.md) |
| Team branch and merge status | [`docs/TEAM_STATUS.md`](docs/TEAM_STATUS.md) |

## Key results

### Benchmark confounds

| Confound | Measured effect |
|---|---|
| Container and native resolution | GLIDE 0.999 → 0.920 |
| Resampling kernel (bilinear vs Lanczos) | ADM 0.657 → 0.855 |
| Per-generator real-domain pairing | CLIP 0.913 within generator → 0.407 leave-one-out |
| Data-shard variance | ±0.07, versus ±0.01 seed variance |
| Calibration | ECE 0.004 in-distribution, 0.51-0.54 under shift |
| Recalibration | isotonic on 30% of target data: ECE 0.02-0.03, accuracy 0.83-0.84 |

### GenImage detector study

Frozen CLIP ViT-B/32 layer-10 CLS (768-d) concatenated with DINOv2-small
patch-token standard deviation (384-d), followed by an L2 logistic probe. No
fine-tuning and no PCA in the final system.

| System | Seen | ADM | GLIDE |
|---|---|---|---|
| CLIP layer 10 | 0.999 | 0.850 | 0.851 |
| DINOv2 patch std | 0.972 | 0.767 | 0.652 |
| **Concatenation** | **0.999** | **0.877** | **0.866** |

Pooled over three shards. Paired bootstrap: **+0.026 on ADM** (p < 0.001) and
**+0.013 on GLIDE** (p = 0.002). The fusion gain replicates on both unseen
generators.

### Frozen deployment model (2026-11-05)

The current implementation freeze uses a 50:50 late fusion of two independently
standardised logistic probes:

- CLIP layer-10 CLS (768-d) on a 128x128 JPEG-90 canonical image;
- DINOv2-small patch-token mean (384-d) on the native RGB image.

The frozen model bundle and complete data/threshold provenance are documented in
[`docs/MODEL_FREEZE.md`](docs/MODEL_FREEZE.md). Runtime scores must be labelled
`model_score`; they are not calibrated probabilities. The WildFake research
handoff is documented in
[`docs/RESEARCH_HANDOFF.md`](docs/RESEARCH_HANDOFF.md).

### Independent external validation (2026-11-24)

The frozen artifact was also tested without refitting or threshold selection on
two new public datasets:

| Test | Rows | Fusion AUROC | Fusion TPR@1% FPR |
|---|---:|---:|---:|
| CIFAKE official test, all 32x32 JPEG | 20,000 | 0.5794 | 0.0265 |
| Synthbuster+ official test, 13 generators | 2,800 | 0.6820 | 0.1135 |

These are negative transfer results, not replacements for the in-domain
W-SEEN numbers. A same-sample 32x32 control also collapses in-domain AUROC,
while a 512x512 Synthbuster control leaves AUROC essentially unchanged. The
practical conclusion is that the current detector is benchmark/domain-specific
rather than universal. Full provenance, per-generator results, paired-content
controls, and reproduction commands are in
[`docs/EXTERNAL_TESTS.md`](docs/EXTERNAL_TESTS.md).

The negative diagnosis was also closed with a routed low-resolution
intervention. After excluding 378 exact train/test duplicates and training only
on the official CIFAKE train split, a dedicated 32x32 probe raises clean-test
AUROC from 0.584 to 0.995 and TPR at 1% FPR from 2.71% to 90.22%. With 50
fit-set images per class, AUROC reaches 0.950 while using separate fixed
development and calibration sets. This is a domain-specific branch, not a
claim that the general detector became universal.

### Routed detector system kernel (2026-11-24)

The single frozen detector is now wrapped in a routed kernel with explicit
domain selection and abstention. This turns the measured failure boundaries into
system behaviour instead of hiding them:

- **low resolution (max side <= 32 px) -> 32x32 specialist**;
- **legacy domain -> frozen CLIP+DINO late fusion**;
- **modern domain -> OpenFakeTiny CLIP branch**;
- **router uncertainty -> `abstain`**.

The router is a supervised legacy-vs-modern fingerprint trained on WildFake
train and OpenFakeTiny core_train, calibrated on the corresponding validation
splits, and evaluated once on held-out test splits. On cached held-out features:

| Domain | Route | Branch AUROC | Branch TPR@1% | Coverage | TPR at threshold | FPR at threshold |
|---|---|---|---:|---:|---:|---:|
| WildFake test (legacy) | legacy 98.5% | 0.9761 | 0.6837 | 98.6% | 0.6813 | 0.82% |
| OpenFakeTiny core_test (2025-26) | modern 93.6% | **0.9632** | **0.6108** | 94.6% | 0.4269 | 1.03% |
| OpenFakeTiny Reddit | modern 96.6% | 0.8313 | 0.3490 | 97.0% | 0.3065 | 0.92% |
| CIFAKE 32x32 | specialist | 0.9945 | 0.9022 | 100% | 0.8983 | 0.97% |

The router separates the two evaluated domains at AUROC 0.9985 and abstains on
2.31% of the mixed test set. This is a **domain fingerprint**, not a universal
OOD detector; a genuinely new domain can still be misrouted. The modern-branch
row uses the seed-0 production artifact; the five-seed replication gives
**0.9592 ± 0.0036 AUROC** and **0.5836 ± 0.0339 TPR@1% FPR**. See
[`docs/SYSTEM_KERNEL.md`](docs/SYSTEM_KERNEL.md) and
[`docs/MODERN_BRANCH.md`](docs/MODERN_BRANCH.md).

A secondary modern-branch check on Synthbuster+ improves ranking from 0.682 to
0.809 AUROC and fixes FLUX/Imagen 3/SD3, but the router still sends 97.7% to
the legacy branch and the fixed-threshold TPR is 1.3%. The system therefore does
not capture the ranking gain on a third domain; target-domain routing and
calibration remain the gate. See
[`docs/SYNTHBUSTER_SECONDARY.md`](docs/SYNTHBUSTER_SECONDARY.md).

### What did not survive replication

- The single-shard claim that GLIDE is much easier than ADM.
- The claim that layer 10 is the unique optimum (the ranking changes with data).
- The claim that PCA-64 improves transfer (the optimum depends on sample size).
- The claim that mean-shift geometry predicts transfer (direction estimates from
  a few thousand images are too noisy).

These are documented rather than hidden. See Section 17 of the experiment log.

## Repository map

```
paper/                  CVPR 2026 LaTeX source and compiled PDF
presentation/           13-slide deck and its build scripts
docs/                   results, verification, theory, literature, figures
src/aidetect/           data adapters, feature extractors, metrics, system kernel
scripts/                runnable experiments, system training/evaluation, CLI
experiments/            cached features and result JSON (features are git-ignored)
experiments/system/     modern branch, router, calibration, and system evaluation JSON
data/                   downloaded shards (git-ignored)
artifacts/               frozen model bundle, manifest, and evaluation record
research/wildfake/       versioned research scripts, notebooks, docs, and JSON results
```

## Reproduction

```bash
# 1. environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py

# 2. data (about 5 GB for three shards of real/BigGAN/ADM/GLIDE)
python scripts/fetch_data.py --pilot
# shard 1 and shard 2 are downloaded similarly; see the fetch script

# 3. audit and features
python scripts/audit_data.py --limit 600
python scripts/extract_clip_layers.py --layers 8,9,10,11,12
python scripts/extract_dino.py

# 4. experiments
python scripts/multiseed_eval.py --cache experiments/features_3shard.npz --keys l10
python scripts/fusion_pair.py \
  --cache-a experiments/features_3shard.npz --key-a l10 \
  --cache-b experiments/features_3shard.npz --key-b dino_patch_std
python scripts/paired_systems.py \
  --clip experiments/features_3shard.npz --dino experiments/features_3shard.npz
python scripts/degradation_eval.py --limit 800

# 5. verification
python scripts/verify_pipeline.py
python scripts/shard_summary.py --key l10 \
  --inputs experiments/multiseed_layers_fine.json \
           experiments/multiseed_rep_l10.json \
           experiments/multiseed_shard2.json

# 6. figures and paper
python scripts/make_figures.py
cd paper && tectonic -X compile main.tex
```

### Routed system kernel

```bash
# requires the OpenFakeTiny and WildFake feature caches locally
python scripts/train_modern_branch.py
python scripts/train_domain_router.py
python scripts/fit_legacy_calibration.py
python scripts/evaluate_system.py

# single-image routed decision (legacy/modern/low-res/unknown)
python scripts/predict_system.py path/to/image.png
```

## Verification

`scripts/verify_pipeline.py` runs 19 checks; all pass. The decisive negative
controls are a label-shuffle test (AUROC 0.494 over 20 shuffles) and a
real-versus-real test on arbitrary halves (AUROC 0.481). Train, validation and
test splits are disjoint for every seed; CLIP features are deterministic and
invariant to batch size (max difference 9.5e-7); a synthetic sinusoid is recovered
at 0.701 of Nyquist against an expected 0.700.

## Tests

```bash
pip install -r requirements-dev.txt
bash scripts/run_tests.sh
```

The current suite is **146 passed, 2 skipped, 54 subtests passed**; the two
skips are pretrained-model integration tests that require downloaded weights.

## Data

- **GenImage** (Zhu et al., NeurIPS 2023 D&B), public Hugging Face mirrors:
  `bitmind/GenImage_*` per generator; real images from
  `Tsomaros/Imagenet-1k_validation`.
- **CNNDetection** (Wang et al., CVPR 2020): matched-size ProGAN control and the
  cross-model test set, read selectively from the 20 GB archive through HTTP range
  requests.

Only three shards per generator are used here. The point of the exercise is that
this is *not enough* for stable fine-grained conclusions.

## Environment

Python **3.10 or newer** is required. The contributor and integration tests
target Python 3.10+ and the latest NumPy/PyTorch dependency ranges.

Apple M4 Max, 48 GB unified memory, PyTorch MPS backend. All features are frozen
and cached to disk; downstream comparisons reuse identical arrays.

## Single-image inference

For the frozen detector CLI, model assets, offline operation and tests, see
[the inference guide](docs/inference-cli.md). This CLI requires the frozen model
handoff in PR #4.

## Routed detector CLI

`scripts/predict_system.py` runs the routed kernel on one JPEG/PNG image. It
returns `route`, `decision` (`ai` / `real` / `abstain`), `model_score`,
`calibrated_probability`, thresholds, branch versions, and the input metadata.
See [`docs/SYSTEM_KERNEL.md`](docs/SYSTEM_KERNEL.md) for the contract and the
held-out evidence.

## Interactive evaluation system (YR)

**v0.1 — initial version.** Available for team testing and review; further
testing, fixes and updates will follow. This is not a final acceptance release.

Run `python scripts/test_system.py --cache-dir .cache/huggingface` and open
<http://127.0.0.1:8765> for image/batch detection, native-image corruption
experiments, imported-score analysis, ROC/calibration diagnostics and exports.
Backbone downloads remain opt-in (`--allow-download`). See
[the test-system guide](docs/yr-test-system.md) for setup, contribution scope,
reproducibility and evaluation limits. Synthetic teaching examples are explicitly
separate from real inference results.
