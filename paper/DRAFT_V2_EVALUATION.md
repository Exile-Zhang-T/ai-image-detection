# Draft v2 — Section 5 (Evaluation)

This draft reports the held-out evidence for the routed system, the modern
branch, the Synthbuster secondary check, and the target-adaptation prototype.
Numbers follow `docs/FINAL_RESULTS.md`, `experiments/system/system_eval.json`,
`experiments/system/openfake_modern_branch_5seed.json`,
`experiments/system/synthbuster_modern_eval.json`, and
`experiments/system/synthbuster_target_adaptation.json`.

---

## 5. Evaluation

### 5.1 Protocol and metrics

We report per-domain results, not one pooled number. For each domain we report
AUROC; TPR at 1% FPR; the route distribution; coverage, defined as the fraction
of inputs that receive an `ai`/`real` decision rather than `abstain`; and TPR/FPR
at the fixed branch threshold. The difference between TPR at 1% FPR and TPR at
the fixed threshold is intentional: the first measures ranking, the second
measures the operating point that would actually ship.

The system table uses the seed-0 modern artifact because that is the deployed
bundle. The five-seed modern estimate is reported separately; mixing the two
without a label would overstate the system.

### 5.2 Routed system results

| Domain | Route | Branch AUROC | Branch TPR@1% | Coverage | TPR@thr | FPR@thr |
|---|---|---|---:|---:|---:|---:|
| WildFake test (legacy) | legacy 98.5% | 0.9761 | 0.6837 | 98.6% | 0.6813 | 0.82% |
| OpenFakeTiny core_test (2025–26) | modern 93.6% | 0.9632 | 0.6108 | 94.6% | 0.4269 | 1.03% |
| OpenFakeTiny Reddit | modern 96.6% | 0.8313 | 0.3490 | 97.0% | 0.3065 | 0.92% |
| CIFAKE 32×32 | specialist | 0.9945 | 0.9022 | 100% | 0.8983 | 0.97% |

*Table 2: Routed system on held-out domains. The modern row uses the seed-0
artifact; the five-seed mean is 0.9592 ± 0.0036 AUROC and 0.5836 ± 0.0339 TPR at
1% FPR.*

Two observations matter more than the average. First, coverage is not 100%: the
router abstains on 1.4% of WildFake test, 5.4% of OpenFake core_test, and 3.0%
of Reddit. Those are inputs for which the system has no branch whose evidence
covers them; returning a decision would be guessing. Second, the fixed-threshold
TPR is lower than TPR at the oracle 1% FPR point on OpenFake (42.7% vs 61.1%).
The threshold is calibrated on OpenFake validation and transferred; the gap is a
real operating-point transfer problem, not a rounding error.

The router separates the two evaluated domains at 0.9985 AUROC and 97.46% route
accuracy on the mixed held-out set. It is a two-domain fingerprint: a new domain
can be misrouted, which is why the ±1 logit band abstains and why the target
profile path exists.

### 5.3 Modern-generator branch

Five seeds, each re-fitting the split, C, threshold, and temperature:

| Evaluation | AUROC | TPR@1% FPR |
|---|---:|---:|
| OpenFakeTiny core_test (2025–26) | 0.9592 ± 0.0036 | 0.5836 ± 0.0339 |
| OpenFakeTiny Reddit | 0.8234 ± 0.0077 | 0.3114 ± 0.0331 |
| core_test, seen families (543 fakes) | 0.9654 ± 0.0038 | 0.6099 ± 0.0344 |
| core_test, new families (66 fakes) | 0.9084 ± 0.0068 | 0.3667 ± 0.0346 |
| WildFake test (legacy domain, seed 0) | 0.6550 | 0.1840 |

*Table 3a: Modern branch, five-seed mean ± sample SD; the WildFake row is the
seed-0 artifact.*

The seed-0 production artifact gives core_test 0.9632 (bootstrap 95% CI
0.9547–0.9714) and TPR@1% 0.6108 (0.5090–0.6798). The gain over the legacy CLIP
branch (0.8467 / 0.3908) is +0.1165 AUROC and +0.220 TPR at 1% FPR on the seed-0
artifact. The gain is concentrated in families represented in training; on 66
completely new-family fakes the AUROC is 0.9084, not 0.96. The branch collapses
on the legacy WildFake domain, which is the direct evidence that routing, not
replacement, is required.

### 5.4 Synthbuster+ secondary check

Synthbuster+ was already inspected during diagnosis, so this is a secondary
check, not an untouched benchmark. No model, threshold, or calibration was fitted
on it.

| System | AUROC | TPR@1% FPR |
|---|---:|---:|
| Frozen legacy fusion | 0.6820 | 0.1135 |
| Modern CLIP branch | 0.8085 | 0.1412 |

The modern branch improves ranking by +0.1265 AUROC and fixes the families it
was built for: FLUX.1-dev 0.491→0.868, Imagen 3 0.508→0.815, SD3-medium
0.567→0.779, SDXL 0.832→0.903. It is mixed or worse on DALL·E 2 (0.742→0.714)
and GLIDE (0.839→0.772). TPR at 1% FPR only moves from 0.1135 to 0.1412, and the
modern branch's fixed OpenFake threshold transfers badly (TPR 1.31%, FPR 0.00%).

The routed system does not capture the ranking gain: the router sends 97.7% of
Synthbuster+ to legacy, 0.2% to modern, and 2.1% to abstain. Coverage is 97.9%;
fixed-threshold TPR is 34.4%, FPR 10.6%, and calibrated ECE 0.2265. The lesson is
the one the pre deck makes explicit: a better ranking on a third domain does not
imply a better system unless routing and calibration transfer.

### 5.5 Target-domain adaptation

When a small labelled target sample exists, `TargetProfile` selects the candidate
branch with the best target AUROC, fits a two-parameter Platt calibration, and
sets the raw threshold at the requested target FPR. The test split is disjoint by
content; the stricter split also holds out 7 of 13 generators.

| Split / target FPR | Test TPR | Test FPR | ECE |
|---|---:|---:|---:|
| Seen generators, 1% | 15.0% | 0.0% | 0.012 |
| Seen generators, 5% | 45.4% | 4.0% | 0.012 |
| Seen generators, 10% | 50.8% | 5.0% | 0.012 |
| Held-out generators, 1% | 13.0% | 0.0% | 0.032 |
| Held-out generators, 5% | 41.1% | 4.0% | 0.032 |
| Held-out generators, 10% | 47.0% | 5.0% | 0.032 |

*Table 3b: Target adaptation on Synthbuster+; selected branch is modern CLIP on
both splits.*

Figure 3 plots the operating curve. The comparison to the default system is the point. On the held-out-generator
split, the default router system reaches 34.1% TPR at 10.0% FPR; the adapted
modern branch reaches 41.1% TPR at 4.0% FPR for a 5% target. At a 1% target the
adapted threshold is too conservative with 100 target reals (13.0% TPR at 0.0%
FPR; the oracle at 1% test FPR is 28.6%). The 1% target is not reliable at this
sample size; the target FPR should be a cost-based knob, not a universal
constant.

A three-class registered-domain selector probe (legacy / modern / target) reaches
63.7% target match at probability 0.9 with 1.3% false target on WildFake, or
83.3% match with 4.5% false at 0.5. Target-vs-other AUROC is 0.968 on WildFake,
0.995 on OpenFake core_test, and 0.994 on Reddit. This supports auto-applying a
registered profile with a high threshold and an abstain band, but it is
supervised registered-domain selection, not open-set OOD.

### 5.6 Ablations and negative results

**Fusion versus CLIP.** In-domain, the fusion improves over CLIP (0.9761 vs
0.9653 on WildFake test); externally, CLIP is more stable than the fused
local-token detector (CIFAKE 0.6516 vs 0.5794; Synthbuster 0.6877 vs 0.6820).
This is why the modern branch is CLIP-only and why the system reports branch
identity rather than hiding the choice in an average.

**Native versus canonical DINO.** Five seeds: native DINO mean 0.9768 ± 0.0025 /
0.6760 ± 0.0364; canonical 0.9707 ± 0.0029 / 0.5607 ± 0.0520; per-seed delta
−0.0061 ± 0.0007, negative on all five seeds. This is an in-distribution result
only.

**Failure boundaries.** StyleGAN LOGO 0.5315; StarGAN 0.6853; LAION-5B strict
LORSO 0.5794 ± 0.0123; ImageNet LORSO 0.7580; Reddit calibration ECE 0.2592.
The old 0.967–0.986 LORSO range is retracted after fixing real-source leakage.
Historical GenImage row identity and producer revisions remain UNVERIFIED; they
are not relabelled as reproduced.

**Coverage.** Router abstention is 2.31% on the mixed held-out set; target
adaptation uses 100 target reals. Neither number is a deployment guarantee.
Coverage and risk must be reported together; a system that abstains less is not
automatically better.

### 5.7 Summary

The system keeps the right branch per domain and exposes the cases where it has
no evidence. The modern branch improves 2025–2026 generator coverage; the 32×32
specialist closes the low-resolution failure; the router prevents the modern
branch from being applied to the legacy domain; target adaptation partially
recovers the third-domain ranking gain. The remaining gaps are explicit: a
two-domain router, a prototype selector, 1% thresholds with small target
samples, and no production monitoring.
