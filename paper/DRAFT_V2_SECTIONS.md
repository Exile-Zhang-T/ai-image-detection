# Draft v2 — Sections 3 and 4 (working text)

This draft turns the audit into a requirements analysis and then describes the
system. Numbers follow `docs/FINAL_RESULTS.md`; protocol labels are kept.

---

## 3. What the Benchmark Measures

We treat the benchmark audit as a requirements analysis, not as a leaderboard.
If a protocol choice can move AUROC by more than a model change, then a system
must control that choice, report it, and not confuse a benchmark score with a
deployment estimate.

### 3.1 Container and native resolution

Table 1 summarises 600 images per source from the GenImage mirror. Real images
are JPEG at roughly 500×377; every synthetic source is PNG at 128 or 256. On a
raw pipeline, CLIP reaches 1.000 on seen BigGAN, 0.888 on ADM, and 0.999 on
GLIDE. After canonicalising to 128×128 with Lanczos, it gives 0.995, 0.855, and
0.920. The GLIDE gap is a container artefact, not a generator signal. Raw
spectral features become worse on ADM after control (0.557 vs 0.694).

| Source | Size | Format | KB | Pixel std |
|---|---|---|---:|---:|
| ImageNet val | 500×377 | JPEG | 129.3 | 0.188 |
| BigGAN | 128×128 | PNG | 22.5 | 0.107 |
| VQDM | 256×256 | PNG | 91.9 | 0.135 |
| ADM | 256×256 | PNG | 138.7 | 0.208 |
| GLIDE | 256×256 | PNG | 61.9 | 0.148 |

*Table 1: Data audit on the GenImage mirror (600 images per source).*

### 3.2 Resampling kernel

Even after size equalisation, interpolation matters. BigGAN is native at 128
while ADM and GLIDE are native at 256; bilinear downsampling creates
scale-dependent aliasing that the detector learns as a shortcut. The
128-bilinear cell is an outlier: ADM 0.657 and GLIDE 0.716. With Lanczos
antialiasing the result is stable across 96–256: ADM 0.855 and GLIDE 0.920.
A system that silently uses different resamplers for training and serving is
therefore measuring its own preprocessing.

### 3.3 Real-domain pairing

The CNNDetection cross-model set has 100 real and 100 fake images per generator
at 256×256 PNG. Real images are not shared: BigGAN uses indoor scenes, GauGAN
baseball fields, StarGAN portraits, StyleGAN cats, and StyleGAN2 horses. Within
a generator CLIP averages 0.913; leaving each generator out gives 0.407, and
0.191 on StyleGAN, below chance. The fold changes the generator and the real
distribution at the same time. It is not evidence of a generator-only
generalisation failure, and it is not safe to call the result “cross-generator
generalisation”.

### 3.4 Data-shard variance

Every result above used one storage shard per source. We downloaded a second
shard and a third shard and repeated the pipeline. Seed-to-seed standard
deviation is 0.01–0.02; shard-to-shard standard deviation is 0.068–0.077. The
per-shard mean for ADM is 0.784 ± 0.077 and for GLIDE 0.845 ± 0.068; pooling the
three shards gives 0.850 and 0.851. The ADM/GLIDE contrast does not replicate:
GLIDE looks much easier on shard 0, slightly harder on shard 1, and ADM is
substantially harder on shard 2. Real-only features can identify the shard at
AUROC 0.998–1.000, so the shard is a near-perfect nuisance variable.

This is the audit result with the largest consequence for the paper: fine-grained
conclusions—which layer is optimal, how many principal components help, which
unseen generator is easier—are not stable unless shard-level uncertainty is
reported. A single-seed, single-shard comparison is not a system claim.

### 3.5 Negative controls

Two controls make the audit non-vacuous. Shuffling labels destroys the signal
(mean AUROC 0.494 over 20 shuffles), and an arbitrary split of real images does
not generalise (AUROC 0.481). The pipeline verification passes 19/19 checks,
including split disjointness, feature determinism, batch-size invariance, and a
synthetic spectral sanity check. These controls are part of the evaluation
contract, not an appendix.

### 3.6 Implication for the system

The audit gives four requirements. (i) Pin data revisions and splits; a result
without a protocol is not reproducible. (ii) Report TPR at a low FPR, not only
AUROC; deployment costs are asymmetric. (iii) Report per-domain and per-generator
results; averages hide failure boundaries. (iv) Report uncertainty at the level
that actually varies—here, the shard, not only the seed. The system in Section 4
is built to satisfy these requirements.

---

## 4. System Design

### 4.1 Evaluation contract

All system numbers obey one contract: pinned dataset revisions and SHA-256;
disjoint generator and real-source splits; TPR at 1% FPR with 1,000-draw
stratified bootstrap intervals; label-shuffle and real-vs-real negative controls;
per-domain and per-generator reporting; and a versioned artifact with a SHA-256.
The contract is deliberately stricter than a benchmark leaderboard: it is
designed to make a negative result visible.

### 4.2 Frozen baseline

The baseline is a two-branch late fusion. The CLIP branch uses ViT-B/32 layer-10
CLS (768-d) on a canonical 128×128 Lanczos/JPEG-90 image, with a standardised
balanced L2 logistic probe (`C=0.01`). The DINO branch uses DINOv2-small mean
patch tokens (384-d) on the native RGB image, with a separate probe (`C=1.0`).
The final score is the unweighted 50:50 average of the two AI-class
probabilities, and the threshold is the 99th percentile of validation real
scores (0.86056). The frozen artifact is
`wildfake-clipdino-mean-latefusion-v1` with SHA-256
`2cfa3e8d…72a86`.

On the WildFake 30k in-distribution split (70/15/15, group × condition), the
baseline reaches AUROC 0.9761 and TPR at 1% FPR 0.6837. A five-seed comparison
of native versus canonical DINO preprocessing gives S5 0.9768 ± 0.0025 /
0.6760 ± 0.0364 and S6 0.9707 ± 0.0029 / 0.5607 ± 0.0520; the per-seed delta is
negative on all five seeds. This is an in-distribution result, not
cross-generator evidence.

### 4.3 External failure boundaries

The baseline is not universal. Without refitting or threshold selection:

| Test | AUROC | TPR@1% FPR |
|---|---:|---:|
| CIFAKE official test, 20k at 32×32 | 0.5794 | 0.0265 |
| Synthbuster+ official test, 2.8k / 13 generators | 0.6820 | 0.1135 |
| OpenFakeTiny core_test, 2025–2026 generators | 0.8467 | 0.3908 |

Figure 2 visualises the ranking, the low-FPR operating point, and the
per-generator paired wins. The failure is heterogeneous. On Synthbuster+, FLUX.1-dev has a same-content
paired win of 50.0%, Imagen 3 54.5%, and SD3-medium 58.5%, while DALL·E 3 reaches
93.5% and GLIDE 90.0%. Scores are saturated: on CIFAKE the median fusion score
is 0.9908 for real images and 0.9956 for fake images, so the fixed threshold
sends 88.4% of real images to the AI class.

A same-sample resolution control separates one cause from the others: resizing
in-domain images to 32×32 and JPEG-90 drops BigGAN AUROC from 0.9374 to 0.5535,
ADM from 0.7193 to 0.4924, and GLIDE from 0.8956 to 0.4126. A 512×512 control on
Synthbuster+ leaves AUROC essentially unchanged (0.6877 → 0.6844), so the modern
failure is not a canvas-size artefact. The system therefore needs two
interventions: a low-resolution branch and a modern-generator branch.

### 4.4 Routed system

Figure 1 shows the four parts.

**32×32 specialist.** Inputs with max side ≤ 32 are routed to a dedicated
CLIP+DINO probe trained on the official CIFAKE train split (70% fit / 15% dev /
15% calibration), after removing 378 exact train/test image duplicates. Clean-test
AUROC rises from 0.584 to 0.9945 and TPR at 1% FPR from 2.71% to 90.22%. The
specialist requires labelled low-resolution data; it is a domain-specific branch,
not a zero-shot fix.

**Modern-generator branch.** A CLIP-only probe is trained on 2,500
generator-disjoint OpenFakeTiny images (`core_train + core_validation`), with a
label × family stratified 80/20 fit/calibration split (2,001 fit + 499
calibration), 5-fold C selection on the fit part, and temperature/Platt
calibration on the calibration part. Five seeds give core_test AUROC 0.9592 ±
0.0036 and TPR at 1% FPR 0.5836 ± 0.0339; the production seed-0 artifact gives
0.9632 / 0.6108. The gain is concentrated in families represented in training:
new-family AUROC 0.9084 ± 0.0068 versus 0.9654 ± 0.0038 on seen families. The
branch collapses on the legacy WildFake domain (0.6550), so it must be routed,
not used as a replacement.

**Domain router.** A supervised legacy-vs-modern CLIP-L10 probe is trained on
WildFake train and OpenFakeTiny core_train, calibrated on the corresponding
validation splits, and evaluated once on held-out test splits. The held-out
domain AUROC is 0.9985; route accuracy is 97.46%; 2.31% of a mixed held-out set
falls in the ±1 logit band and is abstained. WildFake test routes 98.54% to
legacy; OpenFake core_test routes 93.60% to modern. The router is a two-domain
fingerprint, not a universal OOD detector.

**Decision contract.** The system returns `ai`, `real`, or `abstain`. A score
carries `model_score`, `calibrated_probability` (when calibration evidence
exists), `threshold`, `route`, `domain`, branch versions, and input metadata.
The legacy branch uses temperature calibration (test ECE 0.053 → 0.028); the
modern branch uses Platt/temperature calibration; the 32×32 specialist returns
`calibrated_probability: null` and `calibration: unavailable`. Unknown router
inputs return `abstain`, not a guessed branch.

**Target profiles (optional).** When a small labelled target sample exists, a
`TargetProfile` selects the branch with the best target AUROC, fits a two-parameter
Platt calibration, and sets a threshold at the requested target FPR. The profile
is applied only when the caller declares the target domain. A three-class
registered-domain selector can auto-apply the profile at a high threshold; its
false-target rate on WildFake is 4.5% at probability 0.5 and 1.3% at 0.9, so it is
a probe, not a production OOD detector.

### 4.5 What the system does not claim

The routed system is not a universal detector. The router is a two-domain
fingerprint; the modern branch covers modern families but not arbitrary new ones;
calibration is an in-domain statement; the target adaptation prototype uses
labelled target rows and is not zero-shot; the system is a functional kernel, not
a deployed service with monitoring, authentication, or a human-review queue. The
evaluation in Section 5 is organized to make these boundaries explicit.

---

## Notes for the LaTeX conversion

- Figure 1: `figures/fig_system_architecture.pdf`.
- Table 1: audit table above.
- Figure 2/Table 2/3 come from Section 5.
- Citations: add Platt 1999, Guo 2017, Geifman & El-Yaniv 2017, Lee 2018,
  Sun 2022, Bammey 2024, Bird & Lotfi 2024, OpenFake.
- The audit prose is deliberately compressed; the detailed layer/PCA/direction
  analyses move to supplementary or are dropped.
