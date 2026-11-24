# Draft v2 — Abstract and Introduction

Working title: **From 0.99 to “I Don’t Know”: A Routed, Calibrated System for
AI-Generated Image Detection**

This is a writing draft for review, not a submission. Numbers follow
`docs/FINAL_RESULTS.md`; prototype results are labelled as such.

---

## Abstract (draft, ~220 words)

AI-generated image detectors are usually reported as a single AUROC. We argue
that a deployable detector is a decision system: it must know which domain it is
in, calibrate its score, and abstain outside its evidence. We first audit two
public benchmarks and show that container and native resolution, resampling
kernel, real-domain pairing, and data-shard variance move AUROC by 0.07–0.51
across the four confounds, more than typical model gains. A reproducible frozen CLIP+DINO
baseline reaches 0.976 in-distribution AUROC, but only 0.579 on CIFAKE, 0.682 on
Synthbuster+, and 0.847 on 2025–2026 generators. We therefore build a routed
system: a 32×32 specialist (0.995 AUROC), a modern-generator branch trained on
2,500 generator-disjoint images (0.959 ± 0.004 AUROC over five seeds), and a
legacy-vs-modern domain router (domain AUROC 0.9985) that abstains on 2.31% of a
mixed held-out set. Each domain keeps the branch whose evidence covers it, and
the system reports a calibrated probability only where calibration evidence
exists. A target-domain adaptation prototype then selects a branch, fits Platt
calibration, and targets an operating FPR; on a held-out-generator split it
reaches 41.1% TPR at 4.0% FPR for a 5% target, while a 1% target is unreliable
with 100 target reals. We report the boundaries and negative results: a high
score is not deployment readiness, and a detector that cannot say “I don’t
know” is not a detector one can deploy.

---

## 1. Introduction (draft)

A detector for AI-generated images is often presented as a classifier with a
score. The implicit product claim is simple: a high score means the image is
generated, a low score means it is real. That claim hides three decisions. Which
domain is this image from? How much should we trust the score? And when should
the system refuse to answer? A detector that answers all three is a decision
system; a detector that answers only the first is a benchmark artifact.

This distinction matters because the score is often excellent where it is
measured. On the generator families used for training, our frozen baseline
reaches 0.976 AUROC and 68.4% TPR at 1% FPR. On public external data it collapses:
0.579 on CIFAKE, 0.682 on Synthbuster+, and 0.847 on OpenFakeTiny's 2025–2026
generators. The gap is not a bug in the ranking. It is a coverage problem: the
model has never seen the relevant resolution, generator family, or real-image
domain. A single threshold cannot repair it.

Before building the system, we audited what the benchmark measures. Four
confounds each move AUROC by an amount comparable to a model improvement:
container and native resolution (GLIDE 0.999→0.920), resampling kernel (ADM
0.657→0.855), pairing each generator with a different real domain (CLIP
0.913→0.407), and data-shard variance (±0.07 versus ±0.01 seed variance). These
are not exotic failures; they are properties of the data collection and
preprocessing pipeline. A benchmark score without a protocol is therefore not a
deployment estimate.

We use the audit as a design requirement, not as the final result. The system we
build has four parts. First, an auditable evaluation contract: pinned revisions,
disjoint generator and real-source splits, TPR at 1% FPR, bootstrap intervals,
negative controls, and per-domain reporting. Second, a reproducible frozen
baseline: CLIP layer-10 CLS plus DINOv2 mean patch tokens, two independent linear
probes, and a 50:50 score fusion. Third, two domain-specific branches and a
router: a 32×32 CIFAKE specialist, a modern-generator CLIP branch trained on
generator-disjoint OpenFakeTiny data, and a supervised legacy-vs-modern router
that abstains when its logit falls inside a ±1 band. Fourth, a target-domain
adaptation prototype that selects a branch, fits Platt calibration, and sets a
threshold for a requested target FPR when a small labelled target sample is
available.

Our contributions are:

1. **A quantified benchmark audit.** Container/resolution, resampling,
   real-domain pairing, and shard variance can change AUROC by 0.07–0.51 across
   the four confounds; shard variance is 3–8× seed variance. We keep the negative controls.
2. **A reproducible frozen baseline and an external failure map.** The baseline
   reaches 0.9761 in-distribution AUROC and 0.6837 TPR at 1% FPR; external
   tests expose 0.579/0.682/0.847 failure boundaries and a 32×32 collapse.
3. **A routed system with explicit decisions.** The 32×32 specialist raises
   CIFAKE AUROC from 0.584 to 0.995; the modern branch raises OpenFakeTiny
   2025–2026 AUROC from 0.847 to 0.959 ± 0.004 over five seeds; the router
   separates legacy and modern domains at 0.9985 AUROC and abstains on 2.31% of
   a mixed held-out set. The output is `ai`, `real`, or `abstain`, with branch
   versions and calibrated probabilities.
4. **A target-domain adaptation prototype.** On a held-out-generator
   Synthbuster+ split, branch selection plus Platt calibration reaches 41.1%
   TPR at 4.0% FPR for a 5% target, above the default legacy operating point
   (34.1% at 10% FPR). A 1% target is too conservative with 100 target reals
   (13.0% TPR at 0% FPR; oracle 28.6%). A registered-domain selector probe
   reaches 63.7% target match at 0.9 with 1.3% false target on WildFake.
5. **A boundary statement.** The router is a two-domain fingerprint, not a
   universal OOD detector; the modern branch is a coverage improvement, not a
   universal generator detector; calibration is domain-specific. The system is
   a functional kernel, not a deployed service.

The rest of the paper follows the system line. Section 2 positions the work
relative to frozen-representation detectors, benchmark audits, calibration,
selective prediction, and OOD detection. Section 3 condenses the audit and its
negative controls. Section 4 describes the evaluation contract and the routed
system. Section 5 reports per-domain results, including the modern branch
five-seed study and the Synthbuster secondary check. Section 6 describes target
adaptation and the selector probe. Section 7 states what we learned and what the
system still cannot do.

We do not claim a new backbone or state-of-the-art benchmark numbers. The claim
is narrower and, we think, more useful: a detector is deployable only when it
knows its domain, reports a calibrated risk, and abstains when it does not. The
same evidence that makes the system credible also defines its limits.

---

## Open decisions for the team

1. Title: the “0.99 to I don’t know” phrasing is memorable but informal; the
   alternative is *What a Detector Must Know: Domain Routing, Calibration, and
   Abstention for AI-Image Detection*.
2. Contribution order: audit first (current) versus system first. We recommend
   audit → failure → system, because the external failure motivates the design.
3. Target adaptation: main section (current plan) or future work if the 6-page
   limit is tight.
4. How much of the current audit detail stays in the main paper; the plan moves
   layer/PCA/direction/spectral/diffusion-residual details to supplementary.
