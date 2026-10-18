# AI-Generated Image Detection

Research sandbox for **Topic 6 (AI-Generated Image Detection)** of MAIE5421 / ARIN5201
Computer Vision (Fall 2026), and for asking a broader question:

> When a detector says "AI-generated", what is it actually looking at?

This repository is deliberately *not* just an implementation of the course proposal.
The proposal is the safety net. Here we explore the problem from several angles —
empirical, spectral, information-theoretic, and decision-theoretic — and keep the
negative results.

## Status

| Area | State |
|---|---|
| Repository scaffold | done |
| Literature scan (2024-2026) | 114 papers screened, see `docs/literature-survey.md` |
| Research plan | see `docs/research-plan.md` |
| Data acquisition | in progress (GenImage subsets) |
| Baselines | pending |

## Research questions

**RQ1 — Content shortcut.** How much of a frozen foundation model's cross-generator
accuracy is explained by content and class priors rather than generator-specific
evidence? Content-matched and content-held-out splits should give different answers;
we measure the gap.

**RQ2 — Independence of cues.** Do spectral residuals and semantic features carry
*independent* information about the generator? We test this with conditional mutual
information estimates, CCA, and per-sample error overlap rather than assuming that
"different features" means "complementary features".

**RQ3 — Decision rule under shift.** For a fixed frozen representation, which decision
rule degrades least when the generator changes: a trained linear probe, a k-NN rule,
a class-conditional Gaussian (Mahalanobis) rule, or a calibrated ensemble?

**RQ4 — Risk control.** Can an abstention rule give a usable guarantee on false-positive
rate for generators never seen during training? This is the decision-theoretic thread,
and the one most likely to produce a genuinely novel contribution.

## Repository map

```
docs/            research plan, literature survey, experiment notes
src/aidetect/    library code
  data/          dataset adapters and split construction
  features/      frozen-backbone and spectral feature extractors
  models/        probes, discriminants, small detectors
  eval/          metrics, calibration, conformal/risk control
scripts/         runnable entry points
configs/         experiment configs
experiments/     results, logs, figures (git-ignored except summaries)
notebooks/       exploratory analysis
```

## Data

Primary benchmark: **GenImage** (Zhu et al., NeurIPS 2023 D&B).

| Generator | Family | Role |
|---|---|---|
| BigGAN | GAN | training / seen |
| Stable Diffusion 1.4 | diffusion | training / seen |
| ADM | diffusion | unseen test |
| GLIDE | diffusion | unseen test |

Public mirrors on Hugging Face: `jzousz/GenImage` (all eight generators) and
per-generator `bitmind/GenImage_*` datasets. Real images are ImageNet-class aligned;
we still audit resolution, compression and class distributions before drawing any
cross-generator conclusion.

Note on the held-out set: ADM and GLIDE are both diffusion models, so this split tests
generalisation to unseen *diffusion* generators, not to unseen GANs. Any claim beyond
that needs an additional GAN source.

## Hardware

Apple M4 Max, 48 GB unified memory. PyTorch MPS backend. Experiments are sized for a
single machine: frozen-feature extraction plus lightweight probes, not end-to-end
training of large backbones.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

## Principle

Every number in this repository should be reproducible from a script in `scripts/`
and a config in `configs/`. Analyses that cannot be reproduced are labelled as
exploratory in `docs/`.
