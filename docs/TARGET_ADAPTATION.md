# Target-Domain Adaptation Prototype

Status: **prototype on `research/target-adaptation`**, not merged to `main` and
not part of the pre v5 deck. Synthbuster+ was already inspected during
diagnosis; this is a method prototype, not an untouched benchmark.

## Why

The secondary Synthbuster+ check showed the core deployment gap:

- the modern branch ranks Synthbuster+ at **0.8085 AUROC** versus **0.6820** for
  legacy fusion;
- the router still sends **97.7%** to legacy;
- the modern branch's fixed OpenFake threshold gives only **1.31% TPR** at
  **0.00% FPR**.

Ranking is not the bottleneck; branch selection, calibration, and the operating
point are.

## Method

Input: a small labelled target sample with real / AI labels.

1. Candidate branches: legacy fusion, legacy CLIP, modern CLIP.
2. Select the branch with the best target AUROC.
3. Fit a two-parameter Platt calibration `sigmoid(a * logit(score) + b)` on the
   target sample; require `a > 0` so the ranking is preserved.
4. Set the raw decision threshold at the requested target FPR on the target
   reals.
5. Persist a `TargetProfile` (domain, branch, Platt parameters, threshold,
   target FPR, candidate AUROCs) that the serving path applies only when the
   caller declares the matching target domain.

The test split is never used for branch selection, calibration, or thresholding.
Because real and fake rows share an `image_id` in Synthbuster+, adaptation and
test are split by content ID; the second split additionally holds out generators.

## Serving integration

`SystemDetector.predict(..., target_profile=profile)` and
`scripts/predict_system.py --target-profile profile.json` apply a declared
profile before automatic routing. The profile path bypasses the router and the
low-resolution route; the caller is explicitly declaring the target domain.
The output adds:

```json
{
  "route": "target_profile",
  "domain": "synthbuster-heldout-generator_heldout-content",
  "route_reason": "declared_target_profile",
  "calibration": "platt",
  "model_score": 0.17,
  "calibrated_probability": 0.18,
  "threshold": 0.17,
  "calibrated_threshold": 0.48,
  "decision": "real",
  "target_profile": {"branch": "modern_clip", "target_fpr": 0.01}
}
```

This is deliberately **not** automatic domain detection: the caller must
declare the target domain, and a profile should only be used for that domain.

## Results

### Seen-generator / held-out-content

Adaptation: 1,400 rows (100 real, 1,300 fake); test: 1,400 disjoint rows.
Selected branch: **modern CLIP** (adaptation AUROC 0.7996, test AUROC 0.8179).

| Target FPR | Adapted threshold | Test TPR | Test FPR | Test ECE |
|---:|---:|---:|---:|---:|
| 1% | 0.170 | 15.0% | 0.0% | 0.012 |
| 5% | 0.026 | **45.4%** | **4.0%** | 0.012 |
| 10% | 0.019 | 50.8% | 5.0% | 0.012 |

### Held-out-generator / held-out-content (stricter)

Adaptation: 6 generators, 700 rows (100 real, 600 fake); test: the other 7
generators, 800 disjoint rows. Selected branch: **modern CLIP** (adaptation
AUROC 0.8128, test AUROC 0.7992).

| Target FPR | Adapted threshold | Test TPR | Test FPR | Test ECE |
|---:|---:|---:|---:|---:|
| 1% | 0.170 | 13.0% | 0.0% | 0.032 |
| 5% | 0.026 | **41.1%** | **4.0%** | 0.032 |
| 10% | 0.019 | 47.0% | 5.0% | 0.032 |

### Comparison

| System / operating point | Test TPR | Test FPR |
|---|---:|---:|
| Default router system (seen split, 97.4% legacy) | 35.7% | 10.0% |
| Default router system (held-out split, 96.8% legacy) | 34.1% | 10.0% |
| Zero-shot modern, OpenFake threshold (seen) | 1.4% | 0.0% |
| Zero-shot modern, OpenFake threshold (held-out) | 0.9% | 0.0% |
| Adapted modern, target 5% FPR (seen) | **45.4%** | **4.0%** |
| Adapted modern, target 5% FPR (held-out) | **41.1%** | **4.0%** |
| Oracle modern threshold at 1% test FPR (seen) | 31.5% | 1.0% |
| Oracle modern threshold at 1% test FPR (held-out) | 28.6% | 1.0% |

## What this shows

- **Branch selection works:** modern CLIP is selected on both adaptation splits.
- **Platt calibration fixes the score-scale shift:** ECE drops to 0.012/0.032,
  versus 0.43-0.48 with temperature-only calibration.
- **The 1% FPR target is not reliable with 100 target reals:** the 99th
  percentile is the top one or two real scores, so the adapted threshold is too
  conservative (0% test FPR, 13-15% TPR).
- **5% is a practical target:** the adapted system reaches 41-45% TPR at ~4%
  FPR, better than the default legacy system's 34-36% at 10% FPR. Target FPR
  must be a cost-based knob, not a universal 1%.
- **The oracle is still far away:** at 1% FPR the modern branch can reach
  28.6-31.5% TPR; adaptation captures only part of it because the calibration
  sample is small and the target distribution differs.
- **Automatic profile selection is a promising probe, not production:** a
  three-class registered-domain selector reaches 83.3% target match at 0.5
  with 4.5% false target on WildFake, or 63.7% match with 1.3% false at 0.9.
  Auto mode is implemented, but the selector artifact is a probe and open-set
  OOD remains open.

## Auto mode (registered-domain selector)

The probe artifact can be used in the serving path when a target profile is
registered:

```python
selector = TargetSelector.load(".../selector_synthbuster_v1.npz")
profile = load_profile(".../synthbuster_seen-generator_heldout-content.json")
detector = SystemDetector(..., target_selector=selector, registered_target_profile=profile)
```

CLI:

```bash
python scripts/predict_system.py image.png \
  --target-selector experiments/system/target_profiles/selector_synthbuster_v1.npz \
  --registered-target-profile experiments/system/target_profiles/synthbuster_seen-generator_heldout-content.json
```

Policy in auto mode:

- target probability >= 0.9 -> apply the registered profile;
- 0.5 <= probability < 0.9 -> `target_uncertain` / `abstain`;
- probability < 0.5 -> normal router.

The selector artifact is a probe (C fixed at 0.01), not a production model.
At threshold 0.9 it matches 63.7% of the target test and false-matches 1.3% of
WildFake; at 0.5 it matches 83.3% and false-matches 4.5%. The 0.9/0.5 band is
deliberately conservative.

## Automatic profile selection (probe)

A declared profile is safe, but can the system detect that an input belongs to
the registered target domain? A probe trains a three-class CLIP-L10 selector
(legacy / modern / target) on WildFake train, OpenFakeTiny core_train, and the
Synthbuster+ adaptation content half. It is evaluated once on the Synthbuster+
test half and on the other held-out domains.

Target-class probability operating points:

| Threshold | Synthbuster target match | WildFake false target | OpenFake false target | Reddit false target |
|---:|---:|---:|---:|---:|
| 0.50 | 83.3% | 4.5% | 0.2% | 0.4% |
| 0.70 | 76.4% | 2.7% | 0.2% | 0.2% |
| 0.90 | 63.7% | 1.3% | 0.1% | 0.2% |
| 0.99 | 34.7% | 0.2% | 0.0% | 0.1% |

Target-vs-other AUROC: WildFake 0.968, OpenFake core_test 0.995, Reddit 0.994.
This is a **supervised registered-domain selector**, not open-set OOD. It is
promising for auto-applying a known target profile with a high threshold and an
abstain band, but the 4.5% WildFake false-target rate at 0.5 is too high for
blind automation. The probe is not integrated into the production system and no
selector coefficients are promoted.

Evidence: `experiments/system/target_selector_probe.json`; script
`scripts/probe_target_selector.py`.

## Claim boundary

Safe:

- Few-shot target adaptation can select a better branch, calibrate its score,
  and choose a target operating point.
- With 100 target reals and a 5% FPR target, the adapted modern branch outperforms
  the default legacy operating point on Synthbuster+.
- The 1% FPR threshold needs more target reals or a tail model; do not claim it
  from 100 reals.

Not safe:

- "Target adaptation solves arbitrary new domains."
- "A 1% FPR target is reliable with 100 labels."
- "The profile routes new domains automatically."

## Reproduce

```bash
python scripts/adapt_target_domain.py \
  --features data/external/synthbuster_features.npz
```

Report: `experiments/system/synthbuster_target_adaptation.json`  
Profiles: `experiments/system/target_profiles/`
