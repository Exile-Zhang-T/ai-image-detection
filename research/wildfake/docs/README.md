# Uncharted

A broad exploration of process-based AI-generated-image detection. The initial
three probes have grown into a mechanism registry; negative results are kept
because they reveal which apparent cues are benchmark confounds.

## The question behind the question

Almost every detector in this field answers one question: **"does this image
contain a pattern that my training set taught me to associate with generators?"**

That framing has a structural weakness. The pattern is defined relative to the
generators you trained on, so the detector learns a boundary between *this*
real set and *those* fake sets. When the generator changes, the boundary moves.
Our earlier experiments measured exactly this: the same representation lost
7-12 AUROC points when the data shard changed, and fine-grained conclusions
did not replicate.

This folder tests a different framing:

> **Detection is process identification, not pattern recognition.**

Instead of asking "does this look fake", ask "what process could have produced
this image, and is that process physically admissible?"

## Mechanism families, three epistemic stances

| # | Mechanism | Question it asks | Stance |
|---|---|---|---|
| 1 | **Physical Consistency Probes** | Does the image obey the causal laws of a camera? | Law-based |
| 2 | **Projective Geometry Consistency** | Can one physical camera explain the line field? | Geometric, law-based |
| 3 | **Transformation Response Spectroscopy** | How does the image respond to a controlled probe? | Active, operator-based |
| 4 | **Depth–Texture Factorization** | Are scene geometry and surface texture causally separable? | Scene-based |
| 5 | **Phase Structure** | Are edges coherent across spatial scales? | Signal-based |
| 6 | **Chromatic Factorization** | Does log-color factor into shading and albedo? | Intrinsic-image |
| 7 | **Semantic Patch Hierarchy** | Is local token organization consistent with the global state? | Relational |
| 8 | **Response Operator Algebra** | Does the transformation obey a real-image operator? | Algebraic |

They are deliberately different. Mechanism 1 tests *laws*; mechanism 2 tests
*marginal structure*; mechanism 3 tests *response dynamics*. If they all fail,
that is informative. If any two of them share a failure mode, that shared
failure is likely the real structure of the problem.

## Why many

One mechanism can always be explained away as a bad implementation. Many
independent mechanisms let us ask a better question:

> Which assumptions do successful detectors share, and which do they only
> appear to share?

The most valuable outcome would be a **connection** between mechanisms that
look unrelated, for example: physical consistency and response spectroscopy
both measure the same underlying operator, just in different bases.

## Working method

This folder is also an experiment in *how to explore*:

- `STATE.md` — where we are, what is open, what is next.
- `LOGBOOK.md` — append-only record of hypotheses, actions, results, decisions.
- `DECISIONS.md` — why a direction was chosen or abandoned.
- `MECHANISMS/` — one document per mechanism, with hypotheses and
  falsification criteria written *before* the experiment.

The rule is simple: **write the falsification condition before running the
experiment.** A mechanism that cannot fail is not a mechanism.

## Status

The registry now contains forty-four entries, including the external-validation
and failure-boundary experiments. The low-level physical/geometry/operator
stories still do not survive canonicalization and source controls. The
multi-generator data mechanism is real and container-robust for unseen
diffusion models, but it does not cover high-quality GAN faces: WildFake
leave-one-generator-out is 0.935 macro overall, 0.963 for diffusion and 0.842
for GANs, with StyleGAN at 0.532.

The first GAN-side mechanism in this exploration that survives source
controls is a local DINO patch-token representation: on a leak-free
three-GAN subset, StyleGAN patch is 0.762 (linear)/0.776 (RF) versus 0.623
for CLIP, and StarGAN is 0.865 versus 0.647. The full 30k replay is weaker:
patch macro is 0.841, GAN 0.777, StyleGAN 0.650, StarGAN 0.538, versus CLIP
0.935/0.838/0.535/0.669. The cross-source StyleGAN/FFHQ→StarGAN/CelebA-HQ
signal remains positive (mean 0.901, patch 0.868), but it is asymmetric and
not a universal GAN detector. The mean+CLIP fusion reaches 0.951 all-real
and 0.926 nearest-source, but the source-only control is 0.734 and external
transfer is weaker. Early fusion and single-split RF results were
leakage-inflated and are retracted.

The detailed ledger and failure analysis are in `MECHANISM_REGISTRY.md` and
`SYNTHESIS.md`. A Chinese short report is in `FINDINGS_ZH.md`, and the current
phase state is in `STATE.md`; the consolidated 2026-10-19 report is in
`PHASE_REPORT_2026-10-19.md`. This is not a claim that no mechanism can work;
the remaining promising directions are a GAN-specific content-matched cue and
a genuinely different measurement device such as diffusion-prior residual.
