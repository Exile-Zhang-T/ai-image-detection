# Literature Survey (screened 2026-10-18)

Scope: 114 unique arXiv papers retrieved with queries on AI-generated image detection,
synthetic image forensics, AIGC detection and deepfake generalisation, sorted by
submission date (2024-2026). This is a working map, not a finished review.

## Thread A — Foundation-model detectors

The field has moved from handcrafted artefacts to frozen or lightly adapted foundation
models. Representative recent work:

- *Synthetic Image Detection with CLIP: Understanding and Assessing Predictive Cues*
  (arXiv 2602.12381) — directly interrogates what CLIP features encode.
- *Understanding Why Foundation Models Work for Diffusion-Generated Image Detection*
  (arXiv 2608.12155).
- *Anchor-Regularized Adaptation for Generalizable AI-Generated Image Detection with
  DINOv3* (arXiv 2608.15196).
- *Unleashing the Potential of Vision-Language Models for Generalizable AI-Generated
  Image Detection* (arXiv 2608.04935).
- *UC-VLM: Consistency-Driven Learning for AI-Generated Image Detection with
  Vision-Language Large Models* (arXiv 2608.15238).

Open question: are these models learning generator evidence, or a better content prior?

## Thread B — Artefacts, spectra and residuals

- *Beyond Spectral Peaks: Interpreting the Cues Behind Synthetic Image Detection*
  (arXiv 2510.05633).
- *Frequency-Domain AI-Generated Image Detection: Exploring Decoder and Channel
  Attention for Feature Refinement* (arXiv 2609.31723).
- *Effective Synthetic Image Detection via Noise Residual Clustering* (arXiv 2607.10695).
- *Generalized Synthetic Image Detection with Enhanced RGB-Noise Representation
  Learning* (arXiv 2607.06354).
- *Forensic Twins: Self-Supervised Residual Learning for AI-Generated Image Forensics*
  (arXiv 2609.31514).
- *Camera-Noise Residuals for Face-Swap Detection: Redundant, Not Complementary, and
  Why* (arXiv 2610.11683) — a useful warning against assuming complementarity.

## Thread C — Low-rank / geometric structure

- *LoRC: Detecting AI-Generated Images via Low-Rank Collapse in Semantic Residuals*
  (arXiv 2608.20882).
- *Prior-Conditioned Gaussian Discriminants for Generalizable AI-generated Image
  Detection* (arXiv 2608.18523).
- *Structured Local Differential Modeling for AI-Generated Image Detection*
  (arXiv 2608.12811).
- *Relative Patch Response Learning for Generalizable AI-Generated Image Detection*
  (arXiv 2610.11876).

These are the closest to the mathematical direction we want to pursue: represent the
generator's signature as a structured (low-rank, Gaussian, differential) object rather
than as an arbitrary learned direction.

## Thread D — Bias, shortcuts and negative results

- *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*
  (ECCV Workshops 2024; DOI 10.1007/978-3-031-92089-9_6).
- *Reduce the Artifacts Bias for More Generalizable AI-Generated Image Detection*
  (arXiv 2605.14486).
- *Fusion Under Component Failure: Negative Results and Failure Modes in Ensemble
  AI-Generated Image Detection* (arXiv 2609.31749).
- *Training-Free Reconstruction-Based AI-Generated Image Detectors Are Inherently
  Vulnerable to Adversarial Examples* (arXiv 2608.16646).

This thread is the methodological foundation of our plan: audit first, then model.

## Thread E — Continual / open-set / test-time

- *EvoKnow: Continual Knowledge Evolution for AI-Generated Image Detection*
  (arXiv 2610.11381).
- *Test-Time Curriculum for Open-Set AIGC Detection* (arXiv 2608.00559).
- *DECODE: Tackling Representation and Decision Degradation in Continual AI-Generated
  Image Detection* (arXiv 2607.27882).
- *Post-hoc Selective Classification for Reliable Synthetic Image Detection*
  (arXiv 2605.08574).

Relevant to RQ4: selective classification and risk control are already recognised as
necessary, but guarantees under generator shift remain under-explored.

## Thread F — Localisation and explainability

- *Look Closer: Patch-wise Supervision for AI-Generated Image Detection*
  (arXiv 2609.37937).
- *PatchHead: Learning Spatial Patch Evidence for Generalizable AI-Generated Image
  Detection* (arXiv 2608.09223).
- *Explaining AI-Image Detection: What the Heatmap Actually Shows* (arXiv 2607.29581).

## Thread G — Emerging generators and modalities

- *A Benchmark Dataset for MLLM-Generated Image Detection: GPT Image2 & Nano Banana2*
  (arXiv 2608.01258).
- *Beyond Natural Images: Rethinking AI-Generated Image Detection in Documents*
  (arXiv 2609.14352).
- *Video as Natural Augmentation: Towards Unified AI-Generated Image and Video
  Detection* (arXiv 2605.21977).

## What looks saturated vs. open

**Saturated:** another frozen-CLIP probe; another frequency branch; another GAN-vs-real
classifier trained on one generator and reported as "generalizable".

**Open and tractable here:**

1. Quantifying the content shortcut rather than assuming it away.
2. Testing whether two feature families are actually complementary
   (information-theoretic, not architectural).
3. Comparing decision rules on a *fixed* representation, so differences are attributable
   to geometry rather than to training.
4. Giving a risk guarantee under generator shift rather than an average AUROC.
