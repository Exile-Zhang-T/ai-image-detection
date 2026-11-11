# Logbook

Append-only. One entry per experiment or decision. Keep entries short; the
point is to survive context compaction, not to be beautiful.

## 2026-10-18 — Setup

- Created `Uncharted/` with the three-mechanism design.
- Rationale: the earlier project showed that generator-specific pattern
  learning does not transfer reliably. The new hypothesis is that process
  identification transfers better.
- Toolchain: Claude CLI 2.1.301 and Codex CLI available for offloading
  literature scans and code review.

## Template

```
## YYYY-MM-DD — <title>
- Hypothesis:
- Action:
- Result:
- Decision:
```

## 2026-10-18 — Mechanism 1 (Physical Consistency Probes)

- **Hypothesis:** camera-physics laws (shot noise, CFA, JPEG grid, noise-content
  independence) transfer across generators better than appearance features.
- **Action:** implemented four probes (20 features) and evaluated on 800
  images/source in three modes: native, canonical 128x128 Lanczos, and native
  128x128 center crop (no resampling).
- **Result (AUROC, seen / ADM / GLIDE):**
  - native: 0.979 / 0.666 / 0.881
  - canonical (Lanczos+JPEG): 0.936 / **0.499** / 0.870
  - native crop: 0.899 / 0.614 / **0.934**
  - CLIP L10 alone (reference): 0.999 / 0.857 / 0.939
  - fused CLIP+PCP: 0.999 / 0.816 / 0.939
- **Interpretation:** the ADM signal is largely a native-resolution artefact.
  After the shared pipeline it is at chance. GLIDE retains a strong physical
  signature (0.934) that survives cropping, but it is redundant with CLIP
  (fusion does not help).
- **Decision:** Mechanism 1 is falsified as a general mechanism. It is kept as
  a diagnostic: it shows that GLIDE's signature is physical/persistent while
  ADM's is not.

## 2026-10-18 — Generic one-class baseline (demoted)

- **Hypothesis:** a one-class Gaussian/PCA/kNN on the old CLIP+DINO features
  transfers without learning a fake boundary.
- **Action:** implemented the real-only baseline and shard protocol, then
  stopped after reviewing the design.
- **Result:** no headline result is claimed. The representation and density
  estimator are both standard; this would repeat the previous project rather
  than test a new mechanism.
- **Decision:** keep the code as a negative/control baseline only. Mechanism 2
  was reassigned to projective geometry.

## 2026-10-18 — Mechanism 2 (Projective Geometry Consistency)

- **Hypothesis:** real photographs have a globally consistent vanishing-point
  structure; generated images may be locally plausible but fail the incidence
  test.
- **Action:** extracted line-field features from 800 images/source on each of
  three shards; compared line statistics, geometry, concatenation, and
  line-residualized geometry. A line-shuffle control was run on a 300/source
  shard-0 pilot.
- **Result (mean AUROC, 5 seeds, 3 shards):**
  - seen BigGAN: line 0.788, geometry 0.754, combined 0.816;
  - ADM: line 0.312, geometry 0.511, combined 0.418;
  - GLIDE: line 0.498, geometry 0.564, combined 0.567.
  - Shard ranges are huge (ADM geometry 0.183; GLIDE line 0.471).
  - After line-count matching in the pilot, the apparent geometry signal
    disappeared or reversed for ADM.
- **Interpretation:** edge/line density transfers poorly and the VP-consistency
  feature does not carry a stable cross-generator signal. This is a benchmark
  appearance/line-statistic effect, not evidence for a universal projective
  law.
- **Decision:** Mechanism 2 is falsified. Keep the extractor and result as a
  controlled negative, not as a detector.

## 2026-10-18 — Depth–Texture Factorization

- **Hypothesis:** a generated image may violate the separation between scene
  geometry and surface texture; a depth model can expose this without learning
  a fake-image boundary.
- **Action:** measured depth smoothness, planarity, depth-image edge coupling,
  texture-depth coupling, Lambertian shading residual, and horizontal-flip
  depth consistency on 300 images/source for each of three shards.
- **Result (mean AUROC, 5 seeds, 3 shards; canonical depth input):**
  - seen BigGAN: all 0.925, geometry 0.891, texture-related 0.776;
  - ADM: all 0.515, geometry 0.420, texture-related 0.619;
  - GLIDE: all 0.738, geometry 0.653, texture-related 0.740.
  - ADM and GLIDE shard ranges are large (ADM all 0.298; GLIDE texture 0.401).
- **Interpretation:** the depth model provides a strong seen-generator cue and
  some GLIDE signal, but no stable ADM transfer. The GLIDE signal is no better
  than the texture-related control. This is not evidence for a scene-level
  factorization law.
- **Decision:** falsified as a general mechanism; keep the extraction pipeline
  as a reusable measurement device and negative result.

## 2026-10-18 — Transformation Response Spectroscopy

- **Hypothesis:** transformation-response profiles expose the image formation
  operator and add information beyond static low-level statistics.
- **Action:** applied JPEG, resize, blur, noise, and tone probes at a fixed
  256-pixel working resolution; compared static descriptor, response vector,
  and their concatenation. Ran the controlled 256x256/JPEG-q90 pipeline on
  three shards, 300 images/source, five seeds.
- **Result (controlled, mean AUROC over shards):**
  - seen BigGAN: static 0.997, response 1.000, combined 1.000;
  - ADM: static 0.671, response 0.652, combined 0.658;
  - GLIDE: static 0.986, response 0.994, combined 0.994.
  - Before canonicalization, ADM response reached 0.859; it collapsed to
    0.652 after shared preprocessing. The native-image signal was therefore a
    container/resolution artifact amplified by the probes.
  - ADM shard means ranged from 0.54 to 0.86 even after canonicalization.
- **Interpretation:** response profiles do not add a stable signal beyond
  static statistics. The only apparent gain is on GLIDE, where the static
  low-level descriptor already reaches 0.986. The native ADM result is a
  concrete example of an active probe detecting the benchmark pipeline.
- **Decision:** Mechanism 3 is falsified as stated. The transformation code is
  retained as a diagnostic for container/resolution confounds.

## 2026-10-18 — Scale-Consistent Phase Structure

- **Hypothesis:** real edges retain phase relationships across scales; generated
  decoders may match spectra without preserving multiscale phase coherence.
- **Action:** extracted Gabor phase-congruency features at four scales/four
  orientations after canonicalization; compared phase-only, spectral-only, and
  concatenated probes on three shards (300/source).
- **Result (mean AUROC over shards):**
  - BigGAN: phase 0.873, spectral 0.997, combined 0.996;
  - ADM: phase 0.626, spectral 0.671, combined 0.683;
  - GLIDE: phase 0.753, spectral 0.986, combined 0.984.
  - Phase-only was not better than spectral on either unseen generator;
    concatenation did not add a robust gain.
- **Decision:** falsified as a general mechanism. The phase extractor is kept
  as another controlled negative.

## 2026-10-18 — Chromatic/Shading Factorization

- **Hypothesis:** log-color gradients factor into a common shading mode and a
  chromatic albedo residual; a generator may match color histograms while
  violating this local factorization.
- **Action:** canonicalized images, measured common-mode/chromatic gradient
  fractions, cross-channel gradient correlations, local illuminant dispersion,
  and static color statistics on three shards (300/source).
- **Result (mean AUROC over shards):**
  - BigGAN: factorization 0.803, static color 0.790;
  - ADM: factorization 0.517, static color 0.686;
  - GLIDE: factorization 0.494, static color 0.619.
- **Decision:** chromatic factorization is falsified as a general mechanism;
  it is weaker than the static color baseline on both unseen generators.

## 2026-10-18 — Semantic Patch Hierarchy

- **Hypothesis:** relational structure among frozen patch tokens, rather than
  global appearance, exposes a real/fake process difference.
- **Action:** extracted DINO patch-token covariance, local/long-range token
  similarities, CLS-to-patch agreement, and token dispersion on three shards.
  Compared patch-std, relational, combined, and a real-only Mahalanobis score.
- **Result (mean AUROC over shards):**
  - BigGAN: patch-std 0.657, relational 0.962, all 0.963;
  - ADM: patch-std 0.363, relational 0.615, all 0.614, one-class 0.597;
  - GLIDE: patch-std 0.407, relational 0.706, all 0.701, one-class 0.727.
- **Interpretation:** relational structure is more informative than patch-std
  on both unseen generators, but the effect is modest and shard-sensitive;
  adding it to the CLIP detector did not improve ADM or GLIDE.
- **Decision:** not accepted as a general mechanism; retain as a weak
  semantic-residual control.

## 2026-10-18 — Response Operator Algebra

- **Hypothesis:** a real image's response to each probe should lie on the graph
  of a real-only operator `A_T: f(x) -> f(T(x))`; a generated image may match
  the response values without matching the operator.
- **Action:** fitted affine ridge operators on real rows only, extracted
  twelve residual norms, and compared static, response-delta, operator, and
  combined probes on three shards. Added condition-shuffle and random-operator
  controls, plus a real-only one-class residual model.
- **Result (mean AUROC over shards):**
  - seen BigGAN: operator 0.999; one-class 0.991;
  - ADM: operator 0.529, response 0.652, one-class 0.592;
  - GLIDE: operator 0.968, response 0.994, one-class 0.960.
- **Interpretation:** the operator residual is a strong seen-generator cue and
  a GLIDE cue, but it does not beat the response profile and does not transfer
  to ADM. An earlier exploratory run that appeared near-perfect was discarded
  after the formal row/shape audit.
- **Decision:** falsified as a general mechanism. Keep the operator code and
  controls as a negative result.

## 2026-10-18 — Combination of CLIP and process families

- **Hypothesis:** mechanisms that fail alone may be complementary; concatenate
  CLIP+DINO with projective, depth, response, phase, color, and semantic-patch
  features on identical rows.
- **Action:** fitted the same real+BigGAN logistic probe on three shards and
  compared clip-only, low-level-only, and concatenated inputs.
- **Result (mean AUROC over three shards):**
  - ADM: clip 0.757, low-level 0.669, both 0.787;
  - GLIDE: clip 0.850, low-level 0.988, both 0.977.
  - The ADM concatenation range shrank from 0.161 to 0.039, but this came
    from rescuing one weak shard; it lost 1-2 points on the other two shards.
- **Interpretation:** there is a possible shard-stabilizing complementarity,
  not a general mechanism. On GLIDE the low-level family alone is stronger
  than the concatenation.
- **Decision:** record as a weak combination signal; do not present it as a
  new detector until replicated on more data and a held-out shard.

## 2026-10-18 — Content-conditioned process residual

- **Hypothesis:** after matching CLIP content neighbours, the remaining
  low-level process response may identify the formation process.
- **Action:** matched each image to 10 real training neighbours in CLIP space;
  subtracted the neighbours' mean process feature. Compared raw process,
  residual, CLIP-only, CLIP+residual, content distance, and a random-neighbour
  control. Ran 300/shard for the full process block and 800/shard for the
  response block.
- **Result (800/shard, response block):**
  - ADM: raw process 0.611, residual 0.705, CLIP 0.727, CLIP+residual 0.741;
  - GLIDE: raw process 0.992, residual 0.993, CLIP+residual 0.967.
  - The content-distance control was ADM 0.638 and the random-neighbour
    residual was ADM 0.613.
- **Interpretation:** content matching matters, but the residual does not beat
  CLIP on ADM and hurts GLIDE. The mean gain is driven by a weak shard; it does
  not satisfy the pre-registered mechanism criterion.
- **Decision:** retain as a weak content-conditioning diagnosis, not a new
  detector.

## 2026-10-18 — Multi-instrument depth disagreement pilot

- **Hypothesis:** two independently trained depth models should agree on a
  real image's normalized geometry; disagreement may expose an unstable
  synthetic scene interpretation.
- **Action:** compared Depth Anything V2 Small and V1 Small on 100 images/
  source, canonicalized to 256/JPEG-q90.
- **Result:** a disagreement-only probe reached ADM 0.736 / GLIDE 0.607;
  single-instrument statistics were ADM 0.831 / GLIDE 0.583. The two models
  agreed strongly on most images, and disagreement was not a better mechanism.
- **Decision:** pilot failed the “better than single-instrument” criterion;
  do not expand without a different pair of instruments.

## 2026-10-18 — Mixture of real process laws

- **Hypothesis:** one global real operator averages heterogeneous camera
  processes; a real-only lawbook with cluster-specific operators should give
  a better explanation of real images and reveal fake residuals.
- **Action:** clustered real response fingerprints with K=1/4/8/16, fitted
  per-cluster affine operators, and evaluated minimum-residual features with
  the same real+BigGAN split.
- **Result (mean AUROC, ADM / GLIDE):**
  - K=1: 0.632 / 0.963;
  - K=4: 0.559 / 0.960;
  - K=8: 0.609 / 0.954;
  - K=16: 0.626 / 0.957;
  - response-delta baseline: 0.660 / 0.991.
- **Decision:** falsified. Clustering real response laws did not improve the
  global operator or the response baseline.

## 2026-10-18 — Diffusion inversion attempt

- **Hypothesis:** a real-trained diffusion prior could expose an atypical
  denoising/score residual.
- **Action:** installed the diffusers runtime and attempted to fetch
  `segmind/tiny-sd` for a small pilot.
- **Result:** the large binary download stalled before a usable checkpoint
  completed. No diffusion result is claimed.
- **Decision:** leave this as a next high-cost experiment; do not mix an
  unfinished model into the current conclusions.

## 2026-10-18 — Causal occlusion attribution pilot

- **Hypothesis:** occluding object-level regions should produce a concentrated
  semantic change for real images; generated images may have flatter or
  differently structured attribution.
- **Action:** froze DINOv2 CLS, occluded each cell of a 4x4 grid with mean
  color, and measured the resulting attribution map on 100 images/source.
- **Result:** attribution features reached ADM 0.580 / GLIDE 0.850; structure
  features alone were ADM 0.579 / GLIDE 0.852. The clean DINO magnitude control
  was also near chance.
- **Decision:** pilot failed the unseen-generator threshold; do not expand.

## 2026-10-18 — Second round: Counterfactual View Learning

- **Hypothesis:** a shared MLP trained on clean and counterfactual response
  views should learn a process signal that is stable under missing/perturbed
  probes.
- **Action:** trained clip-only, response-only, joint, joint+TTA, CCN, and a
  response-dimension-shuffled CCN on three shards, 800/source.
- **Result (mean AUROC):**
  - ADM: clip 0.707, joint 0.710, joint+TTA 0.710, CCN 0.772,
    shuffled-CCN 0.775;
  - GLIDE: clip 0.876, response 0.988, joint 0.921, CCN 0.955,
    shuffled-CCN 0.917.
- **Interpretation:** CCN improves the MLP baseline on ADM, but the
  response-shuffled control is equally strong on ADM. That means the gain is
  not evidence that the semantic response structure is being identified; it
  is a regularization/architecture effect. On GLIDE the response-only model
  is stronger than CCN.
- **Decision:** reject as a mechanism; keep as a second-round negative with a
  clear control.

## 2026-10-18 — Second round: end-to-end pixel ResNet18 control

- **Action:** trained an ImageNet-pretrained ResNet18 (layer4 + head) on
  canonical 128x128 pixels from real+BigGAN, across three shards and five
  seeds.
- **Result (mean AUROC over shards):** seen BigGAN 0.993, ADM 0.735,
  GLIDE 0.855. ADM shard means were 0.803/0.745/0.656.
- **Interpretation:** direct deep learning is feasible and strong on the seen
  generator, but does not beat the frozen CLIP+DINO reference on ADM. It does
  not rescue the low-level process hypotheses.

## 2026-10-18 — Second round: image-level counterfactual pairs

- **Action:** trained ResNet18 on clean + transformed pixel views (resize,
  blur, gamma, color shift), with standard pair training and an added
  prediction-consistency loss. Tested clean and TTA predictions.
- **Result (mean AUROC, 5 seeds, 3 shards):**
  - clean: ADM 0.726, GLIDE 0.863;
  - pair: ADM 0.712, GLIDE 0.870;
  - consistency: ADM 0.697, GLIDE 0.815.
  - TTA generally reduced performance (ADM 0.673–0.675, GLIDE 0.772–0.779).
- **Decision:** image-level counterfactual training is falsified as a
  performance mechanism; it does not beat the clean CNN baseline on ADM and
  the consistency loss hurts GLIDE.

## 2026-10-18 — Second round: 800/shard ResNet18 replication

- **Action:** repeated the end-to-end pixel ResNet18 control at 800/source per
  shard, five seeds.
- **Result:** seen BigGAN 0.996; ADM **0.648**, GLIDE **0.846**.
  ADM shard means were 0.683/0.741/0.520.
- **Interpretation:** more data did not improve ADM and exposed a larger
  shard-sensitive failure. The 300/shard ADM 0.735 was not stable.
- **Decision:** use the 800/shard result as the primary CNN control; do not
  tune this backbone further.

## 2026-10-18 — Second round: multi-generator training

- **Action:** added VQDM, MidJourney, and Wukong shard-0 features to the
  frozen CLIP-L10 + DINO representation; compared BigGAN-only,
  BigGAN+VQDM, and all four generators, then tested ADM/GLIDE.
- **Same-shard result (mean, 5 seeds):** BigGAN-only ADM 0.823 / GLIDE 0.880;
  BigGAN+VQDM 0.909 / 0.930; all generators **0.963 / 0.958**.
- **Cross-shard result (train shard 0, test each shard):**
  - all generators ADM mean 0.801, shard values 0.961/0.915/0.528;
  - GLIDE mean 0.804, values 0.958/0.975/0.480.
- **Interpretation:** multi-generator data gives a real same-shard boost and
  helps shard 0/1, but shard 2 collapses to chance. Data diversity is useful,
  but shard shift remains dominant.
- **Decision:** retain as a positive-but-conditional lead; expand only after
  acquiring extra-generator data across all shards.

## 2026-10-18 — Multi-generator shard-1 replication

- **Action:** extracted the available VQDM shard-1 features and repeated
  BigGAN-only vs BigGAN+VQDM on shard 1; also trained on shard 1 and tested
  ADM/GLIDE shard 2.
- **Same-shard result:** BigGAN-only ADM 0.787 / GLIDE 0.693;
  BigGAN+VQDM **0.959 / 0.971**.
- **Cross-shard result:** BigGAN-only ADM 0.800 / GLIDE 0.832;
  BigGAN+VQDM 0.782 / 0.804.
- **Interpretation:** the diversity boost replicates when training and target
  shards match, but does not transfer to shard 2. This is strong evidence for
  a **shard-coupled** effect, not a general data-diversity law.
- **Decision:** keep multi-generator training as a conditional engineering
  lead; do not report the 0.96/0.97 numbers without the cross-shard result.

## 2026-10-18 — Leave-one-generator-out diversity control

- **Action:** on shard 0, held out each available non-BigGAN family in turn;
  trained BigGAN-only vs all remaining families and tested the held-out
  family.
- **Result (mean AUROC):**
  - VQDM: BigGAN-only 0.952, all-others 0.954;
  - MidJourney: 0.680 -> **0.898**;
  - Wukong: 0.705 -> **0.942**.
- **Interpretation:** cross-family diversity is real: MidJourney/Wukong gain
  dramatically from seeing other families. This is a conditional positive
  result, but it does not remove the shard-2 failure.
- **Decision:** keep multi-generator training as the main second-round lead;
  expand data only with matched shards before making a general claim.

## 2026-10-18 — Test-time distribution alignment

- **Action:** trained on source real/BigGAN/VQDM shards 0+1 and evaluated
  unlabeled target-batch mean shift, target z-score, and CORAL on ADM/GLIDE
  shard 2.
- **Result:** raw ADM/GLIDE 0.697/0.760; z-score 0.689/0.748; CORAL
  0.553/0.564; mean shift did not improve ranking.
- **Decision:** feature mean/covariance alignment does not rescue shard 2;
  the target shift is not a simple global translation/linear covariance
  mismatch.

## 2026-10-18 — Calibration under shard shift

- **Action:** trained real+BigGAN+VQDM on shards 0+1; evaluated raw,
  source-temperature, target-isotonic, and target-FPR threshold methods on
  shard-2 ADM/GLIDE with 30% target labels for calibration.
- **Result (mean over five seeds):**
  - ADM raw ECE 0.324 / ACC 0.570; target isotonic ECE **0.075** / ACC 0.581;
  - GLIDE raw ECE 0.268 / ACC 0.633; target isotonic ECE **0.061** / ACC 0.642;
  - source temperature barely changed ECE; AUROC dropped slightly under
    isotonic (ADM 0.653→0.639; GLIDE 0.717→0.705).
- **Interpretation:** target-label calibration is useful for confidence and
  Brier score, but does not fix ranking; it must be reported as a practical
  calibration method requiring 30% labeled target data.

## 2026-10-18 — Multi-generator shard-0+1 -> shard-2 transfer

- **Action:** trained on real/BigGAN/VQDM from shards 0+1 (and the other
  available families from shard 0), then tested ADM/GLIDE shard 2.
- **Result:** BigGAN-only ADM 0.754 / GLIDE 0.853;
  BigGAN+VQDM 0.672 / 0.757;
  all available families 0.662 / 0.666.
- **Interpretation:** adding generator diversity does not transfer to an
  unseen shard; it actively hurts on shard 2. The shard is a stronger
  nuisance variable than the generator-family mix.

## 2026-10-18 — VQDM shard-2 download and same-shard test

- **Action:** downloaded and verified VQDM shard 2 (5,063 parquet rows, 580 MB),
  extracted the same canonical CLIP-L10 + DINO features, and repeated
  BigGAN-only vs BigGAN+VQDM on this shard.
- **Result:** BigGAN-only ADM 0.662 / GLIDE 0.977;
  BigGAN+VQDM ADM 0.589 / GLIDE 0.969.
- **Interpretation:** the multi-generator gain does not reproduce on shard 2;
  adding VQDM actually hurts. The effect is not a general data-diversity law.
- **Decision:** retain multi-generator training only as a shard-specific lead;
  the shard-2 result is the decisive negative control.

## 2026-10-18 — Matched shard-1 data and full cross-shard verdict

- **Action:** downloaded and verified VQDM shard 2 (5,063 rows), MidJourney
  shard 1 (403 rows), and Wukong shard 1 (1,032 rows); extracted the same
  canonical CLIP-L10 + DINO features.
- **Same-shard 1:** BigGAN-only ADM/GLIDE 0.787/0.693;
  BigGAN+VQDM+MidJourney+Wukong **0.970/0.989**.
- **Same-shard 2:** BigGAN-only 0.662/0.977; BigGAN+VQDM 0.589/0.969.
- **Cross-shard 1→2 (independent source seeds):** BigGAN-only
  0.791/0.823; all matched families **0.760/0.804**.
- **Decision:** the multi-generator gain does not reproduce across shards.
  The diversity hypothesis is rejected as a general mechanism; the result is
  a shard-coupled effect. This closes the data-alignment study with a clear
  negative verdict.

## 2026-10-18 — Shard identifiability audit

- **Action:** trained pairwise shard classifiers on frozen CLIP-L10 + DINO
  features from real images (and repeated for every available source), using
  five seeds and 300 images/shard.
- **Result:** pairwise shard AUROC was 0.998–1.000 for every source; balanced
  accuracy was 0.974–0.999. Real images alone are enough to identify the
  shard almost perfectly.
- **Interpretation:** shard identity is a dominant representation variable,
  stronger than the generator cue. Cross-shard failure is not just a weak
  classifier; the benchmark batches encode a strong nuisance signal.
- **Decision:** do not add more single-image classifiers. A shard-removal or
  new randomized data-collection protocol is required before claiming
  cross-shard generalization.

## 2026-10-18 — Shard-adversarial representation pilot

- **Action:** trained a source MLP and a gradient-reversal shard-adversarial
  MLP on all available families from shards 0+1, then tested ADM/GLIDE shard 2.
- **Result:** source MLP ADM/GLIDE 0.563/0.625; adversarial 0.563/0.583.
- **Decision:** a simple representation-level shard removal does not help and
  can hurt GLIDE. The batch nuisance requires a data/protocol intervention,
  not another loss term.

## 2026-10-18 — Pooled/random re-shard control

- **Action:** pooled all feature rows across the three shards and used random
  50/15/35 splits for real+BigGAN, then tested ADM/GLIDE on the same pooled
  distribution.
- **Result:** ADM 0.877 ± 0.008, GLIDE 0.866 ± 0.005.
- **Interpretation:** the signal exists when the batch partition is removed;
  the poor original shard-2 transfer is dominated by the original shard
  partition/collection protocol, not by an absence of learnable evidence.
- **Decision:** this is the strongest evidence that the next intervention must
  be data/protocol-level, not another classifier.

## 2026-10-18 — Kaggle GenImage Conference external test

- **Data:** Kaggle `antorbosuantu/genimage-conference`: 51,200 images, eight
  generators including SD v1.4/v1.5, explicit train/val/test, PNG and JPG96
  variants. Used the JPG96 (`d2`) paths and shared 128/JPEG-q90 canonical
  features.
- **Leave-one-generator-out (BigGAN-only / all-other-generators):**
  - SD v1.4: 0.637 → **0.966**;
  - SD v1.5: 0.644 → **0.957**;
  - Wukong: 0.612 → **0.929**;
  - MidJourney: 0.476 → **0.909**;
  - GLIDE: 0.867 → **0.979**.
- **Matched-volume control (1,680 training fakes, 5 seeds):**
  - SD v1.4: BigGAN-only 0.742, one other family 0.914, seven others 0.964;
  - SD v1.5: 0.755, 0.917, 0.964;
  - Wukong: 0.721, 0.877, 0.936;
  - MidJourney: 0.607, 0.848, 0.907.
- **Interpretation:** with a properly packaged/held-out dataset, multi-generator
  diversity has a real independent gain beyond training volume. The earlier
  GenImage shard failure was a batch-protocol confound, not a refutation of
  data diversity.

## 2026-10-18 — Kaggle PNG (d1) container replication

- **Action:** repeated the eight-generator leave-one-out using the PNG (`d1`)
  version of the same Kaggle dataset, with identical canonical extraction.
- **Result (BigGAN-only → all others):**
  - SD1.4 0.651 → 0.964;
  - SD1.5 0.663 → 0.959;
  - Wukong 0.630 → 0.930;
  - MidJourney 0.495 → 0.899;
  - GLIDE 0.878 → 0.985.
- **Interpretation:** the diversity gain survives the PNG/JPEG96 container
  change. It is not a JPEG-artifact effect.

## 2026-10-18 — Kaggle cross-container test

- **Action:** trained on all other generators in one container and tested the
  held-out generator in the other container (d2→d1 and d1→d2).
- **Result (mean AUROC):**
  - d2→d1: SD1.4 0.945, SD1.5 0.938, MidJourney 0.888, Wukong 0.893,
    GLIDE 0.962;
  - d1→d2: SD1.4 0.939, SD1.5 0.930, MidJourney 0.872, Wukong 0.912,
    GLIDE 0.973.
- **Decision:** the data-diversity effect is container-robust. This is the
  strongest positive result of the exploration.

## 2026-10-18 — OpenFakeTiny external evaluation

- **Data:** OpenFakeTiny train shard (625 images, 52 model labels) and full
  test shard (1,250 images, 18 largely disjoint model labels), with prompt and
  model metadata.
- **Action:** extracted CLIP-L10 + DINO features and trained a logistic probe
  on train real/fake; evaluated on the untouched test split.
- **Result:** overall cross-model AUROC **0.917 ± 0.020** across five source
  subsamples.
- **Interpretation:** a frozen-feature detector transfers to a modern,
  largely disjoint model collection. This is the strongest external evidence
  that the data-diversity result is real, not GenImage-specific.

## 2026-10-18 — Kaggle server feature jobs

- **Action:** created two private Kaggle scripts:
  `exile86/uncharted-openfaketiny-features` and
  `exile86/uncharted-wildfake-features`.
- **Purpose:** decode large image collections remotely with CLIP-L10 + DINO and
  return only compact feature `.npz` files.
- **Status:** both kernels are running. The local OpenFake fallback already
  gave cross-model AUROC 0.917 ± 0.020; the remote result will cross-check it
  and the WildFake job will add 26-generator coverage.

## 2026-10-18 — Full three-shard leave-one-generator-out

- **Action:** with VQDM/MidJourney/Wukong now present in shards 0, 1, and 2,
  held out each extra family in turn and compared BigGAN-only with all other
  families on the same shard.
- **Result (heldout / BigGAN-only -> all others):**
  - shard 0: VQDM 0.952→0.954, MidJourney 0.680→0.898,
    Wukong 0.705→0.942;
  - shard 1: VQDM 0.883→0.942, MidJourney 0.594→0.990,
    Wukong 0.637→0.998;
  - shard 2: VQDM 0.962→0.989, MidJourney 0.982→0.982,
    Wukong 0.986→1.000.
- **Interpretation:** data diversity is a real same-shard cross-family effect,
  broadly replicated across three shards. It still does not solve
  ADM/GLIDE cross-shard transfer.

## 2026-10-18 — OpenFakeTiny full extraction and family audit

- **Data:** Kaggle extracted the full core train+validation (2,500) and test
  (1,250), plus the 1,250-image Reddit test split. Labels were flipped to the
  repository convention `y=1=fake`.
- **Result (5 seeds, C selected on a train-only validation split, final fit on
  all train rows):** pooled test AUROC **0.9585 ± 0.0048**, TPR at 1% FPR
  **0.571**.
- **Family split:** 543 fakes from families seen in training reached
  **0.9651**; only 66 fakes from genuinely new families reached **0.9040**.
  Exact train/test model names have zero overlap, but 12 of 18 test names
  belong to families represented in training (new versions of Flux,
  GPT-image, Midjourney, Z-image, Wan, etc.).
- **Reddit stress test:** AUROC **0.824**; using a threshold set at 1% FPR on
  core reals, Reddit real FPR rose to **4.52%** and fake recall was **44.1%**.
  At a 5% core-real FPR threshold, Reddit real FPR was **17.6%** and fake
  recall **68.5%**.
- **Interpretation:** the jump from the earlier 0.917 (625 train) to 0.959
  changes both training volume (625→2,500) and family coverage (52→66), and
  uses a different train/validation protocol. It is not a clean scaling law.
  The new-family and Reddit numbers are the honest boundary.

## 2026-10-18 — Real-manifold one-class control on OpenFake

- **Action:** fitted Mahalanobis, kNN-10 and IsolationForest scores on the
  1,272 training real images only; no synthetic images were used. The
  supervised CLIP+DINO probe used the same train/test rows.
- **Result (disjoint 70/15/15 real split for the supervised reference):**
  pooled AUROC Mahalanobis **0.403**, kNN **0.428**, IsolationForest
  **0.446**; supervised **0.963**. On genuinely new families the one-class
  scores were **0.381 / 0.372 / 0.386** versus supervised **0.913**.
- **Interpretation:** the “fakes lie off the real manifold” assumption is
  false here. Modern generators can sit closer to the LAION/Pexels manifold
  than ImageNet/DOCCI reals do. This route is rejected as a general mechanism.

## 2026-10-18 — Spectral/noise-residual screen

- **Action:** extracted 28 descriptors from 128×128 PNG and JPEG-Q90 versions
  of the same images: noise-residual moments, radial spectral slope/bands,
  residual autocorrelation, block heterogeneity, spectral peaks, chromatic
  residual correlations, gradient coupling and JPEG-grid energy.
- **Result:** spectral-only pooled AUROC **0.650 (PNG) / 0.669 (JPEG)**;
  new-family **0.597 / 0.617**. Concatenating with CLIP+DINO changed 0.9252 to
  **0.9258** (PNG) and **0.9258** (JPEG), a negligible gain. Random forest on
  the spectral block reached only 0.603.
- **Controls:** the same spectral block classified real sources
  (LAION/Pexels vs ImageNet/DOCCI) at **0.804**, so much of its apparent
  signal is source identity. Best feature group was residual autocorrelation
  at 0.659; chroma/JPEG-grid features were below chance at 0.423.
- **Decision:** reject the spectral/noise-residual block as a general
  detector. The remaining question is content-matched GAN data (FFHQ vs
  StyleGAN), which the WildFake spectral job will test.

## 2026-10-18 — WildFake 26-generator baseline

- **Data:** 30,000 images: 19,500 fake from 26 generators and 10,500 real
  from six sources (LAION-5B, ImageNet, LSUN-Church, FFHQ, AFHQ,
  CelebA-HQ), with 14 transform conditions.
- **Seen-generator split:** stratified 70/15/15 by group×condition, one seed:
  pooled AUROC **0.9710**, TPR at 1% test-FPR **0.585**. Validation-threshold
  TPR was **0.710**, but test-real FPR was 1.69%.
- **Per-generator:** worst were StyleGAN **0.816**, MAGE 0.941, DALL·E 2
  0.949, VQDM 0.957; best were SD-LyCORIS 0.993, OriginalSD 0.993,
  SD-LoRA 0.992.
- **Per-condition:** AUROC stayed in **0.962–0.980** across all 14 conditions;
  JPEG q90 was the lowest (0.9616), with no catastrophic transform.
- **Interpretation:** the seen-generator upper bound is strong, but StyleGAN
  is already an outlier before any generator is held out.

## 2026-10-18 — WildFake leave-one-generator-out: the GAN boundary

- **Protocol:** hold out all test fakes from one generator (112 images),
  train on the other 25 generators plus all real sources, and test against all
  real test images. Twenty-six independent held-out runs.
- **Result:** macro AUROC **0.9346 ± 0.0992**, min **0.5315 (StyleGAN)**,
  max **0.9915 (SD-LyCORIS)**.
- **By family:** six GANs averaged **0.8421 ± 0.1712**; sixteen diffusion
  models averaged **0.9634 ± 0.0254**; four other generative models averaged
  **0.9585 ± 0.0264**.
- **Worst cases:** StyleGAN 0.5315, StarGAN 0.6853, DALL·E 2 0.9003, MAGE
  0.9199, ADM 0.9257, VQDM 0.9352.
- **Bootstrap CIs (1,000 stratified resamples):** StyleGAN
  **0.532 [0.478, 0.582]** (includes chance), StarGAN
  **0.685 [0.638, 0.726]**. The GAN failure is not a small-sample artefact.
- **Threshold transfer:** with the threshold fixed on validation reals,
  StyleGAN recall was **1.8%** and StarGAN recall **2.7%** at roughly 1–2%
  test FPR. This is not a calibration problem; the ranking itself fails.
- **Interpretation:** multi-generator training is real and effective for most
  diffusion models, but it does not cover high-quality GAN faces. This is the
  clearest remaining failure boundary and the target for the next mechanism.

## 2026-10-18 — WildFake leave-one-real-source-out and threshold audit

- **Protocol fix:** the first LORSO run set the 1% threshold on the test reals
  themselves, which makes FPR ≈1% by construction. The corrected run sets the
  threshold only on validation reals from the remaining five sources.
- **Result:** held-out AUROC **0.967–0.986**; val-threshold FPR on the held-out
  real source **1.05–1.65%**; TPR **0.60–0.83**.
- **Interpretation:** within WildFake’s six-source real pool, the threshold
  transfers reasonably. It does not transfer to OpenFake’s Reddit images
  (4.5% FPR), so “real-source robustness” is still domain-limited.

## 2026-10-18 — WildFake spectral kernel

- **Action:** pushed private Kaggle kernel `exile86/uncharted-wildfake-spectral`
  to extract the same 28 JPEG-Q90 spectral features for all 30,000 WildFake
  images on CPU.
- **Purpose:** test the content-matched FFHQ-real vs StyleGAN-fake contrast and
  whether spectral residual cues can fill the GAN gap that CLIP+DINO misses.
- **Status:** complete; 30,000 × 28 feature cache downloaded and aligned
  exactly with the CLIP+DINO cache by `y`/`group` sequence.
- **Standalone:** seen split pooled **0.775** (GAN 0.776, diffusion 0.778).
  Leave-one-generator-out macro **0.749** (GAN 0.737, diffusion 0.755, other
  0.743); worst were VQDM 0.540, styleGAN 0.544, ADM 0.556.
- **Fusion:** CLIP+DINO 0.9346 → **0.9363** macro; GAN 0.842 → **0.850**;
  StyleGAN **0.532 → 0.536**; StarGAN **0.685 → 0.718**. The overall gain is
  tiny and the StyleGAN failure is unchanged.
- **Controls:** spectral real-source accuracy 0.615 (CLIP 0.949), so this
  block is less source-confounded than OpenFake’s spectral block, but still
  weak. Content-matched spectral GAN transfer is 0.46–0.70 almost everywhere;
  even in-domain StyleGAN is only 0.608 (StarGAN 0.994, DF-GAN 0.976,
  BigGAN 0.995).
- **Decision:** reject spectral/noise-residual as a GAN blind-spot fix. Keep
  it only as a weak auxiliary feature; the next GAN mechanism must use a
  different representation (local patch tokens, learned texture, or paired
  real/fake data).

## 2026-10-18 — CLIP/DINO disagreement as abstention

- **Action:** trained separate CLIP and DINO probes on the same WildFake
  split, averaged their probabilities, and used their disagreement
  `|p_clip - p_dino|` as an uncertainty score. Three split seeds.
- **Result:** pooled AUROC was 0.959–0.969; disagreement predicted errors at
  AUROC **0.78–0.81**. Generator-level AUROC and mean disagreement had
  Spearman **−0.86 to −0.91**.
- **Selective prediction:** keeping the 50% lowest-disagreement test rows
  raised AUROC to **0.983–0.989** and TPR at matched 1% FPR from
  **0.44–0.55 to 0.72–0.79**.
- **Important caveat:** retained StyleGAN errors were still **77–83%** and
  retained StarGAN errors **53–68%**. Disagreement is a useful triage signal,
  not a repair for the GAN blind spot. It routes hard cases to review rather
  than detecting them.

## 2026-10-18 — Few-shot label cost by generator

- **Action:** trained the base 25-generator detector, then collected k labeled
  fakes from the held-out generator plus k matched real images (StyleGAN/FFHQ,
  StarGAN/CelebA-HQ, DF-GAN/AFHQ, ImageNet GANs/ImageNet), fitted a small
  specialized probe, and tested on the untouched held-out test split.
- **Result (C selected by 5-fold CV on the few-shot set):** DF-GAN reached
  0.962 with k=2; StarGAN 0.854 at k=10 and 0.941 at k=20;
  GALIP/BigGAN/GigaGAN were near their base performance by k=2–10.
- **StyleGAN exception:** base 0.532; k=10 0.588, k=50 0.674, k=100 0.723,
  k=200 0.800, k=400 0.819. A fixed C=0.1 gives slightly higher values
  (0.743 at k=100, 0.842 at k=400), but the conclusion is the same: hundreds
  of labels are needed and 0.9 is not reached at k=400.
- **Interpretation:** “collect a few examples” is a viable coverage strategy
  for most GANs but not for StyleGAN. The blind spot is a property of the
  generator/feature geometry, not just missing labels.

## 2026-10-18 — Local DINO patch tokens: first positive GAN lead

- **Data path:** downloaded condition-balanced WildFake subsets directly via
  the HF rows API. The local cache has 2,800 images: 420 each for
  StyleGAN/StarGAN/DF-GAN/FFHQ/CelebA-HQ/AFHQ and 140 for BigGAN/ImageNet.
- **Features:** 29 statistics from DINOv2-small’s 256 patch tokens (token-norm
  moments, covariance eigenvalues/effective rank, pairwise cosine-similarity
  distribution, adjacent-token smoothness, CLS-token similarity, local block
  variation). Also kept the 384-d mean token.
- **In-domain (5-fold, 420/group):** patch-only StyleGAN/FFHQ .783,
  StarGAN/CelebA-HQ .910, DF-GAN/AFHQ 1.000. CLIP+DINO is stronger in-domain
  on StyleGAN (.883) but much weaker across generators.
- **Three-generator LOGO with FFHQ fixed:** StyleGAN patch .768 vs CLIP .635;
  StarGAN patch .862 vs CLIP .743; DF-GAN patch .890 vs CLIP .857.
- **Late fusion (25% patch, 75% CLIP):** StyleGAN **.777 [.747,.805]**;
  StarGAN **.885 [.861,.907]**; DF-GAN .957 [.943,.970].
- **Controls:** real-vs-real patch source classifiers tested on StyleGAN
  were .507 (CelebA-HQ), .296 (AFHQ), .547 (ImageNet), so the StyleGAN patch
  signal is not source identity. Same-GAN cross-real-source transfer was
  .797 (FFHQ→CelebA-HQ) and .935 (CelebA-HQ→FFHQ). Leave-one-transform-
  condition-out mean was .820 for StyleGAN/FFHQ and .916 for StarGAN/CelebA-HQ.
- **Top StyleGAN-vs-FFHQ effects:** lower mean token norm, higher top
  covariance eigenvalue, lower participation ratio, higher similarity
  variance, i.e. more anisotropic/low-rank local token structure.
- **Caveats:** only three GANs, 420 images/group, and DF-GAN’s signal is
  animal-content confounded. The face result is a lead, not yet a full
  26-generator mechanism. VQGAN/VQVAE/ImageNet expansion was rate-limited at
  the HF rows API.

## 2026-10-18 — Mixed 6-generator patch/gating check

- **Data:** added BigGAN, VQGAN, VQVAE and ImageNet/church subsets; evaluated
  a six-generator LOGO with each generator paired to its real source.
- **Result (real rows overlapped; superseded by the correction entry below):**
  patch expert macro **0.866**, CLIP+DINO **0.784**, fixed
  0.25-patch fusion is not robust (DF-GAN drops), and a real-source-trained
  face/object gate reaches only **0.843–0.850** macro.
- **Failure mode:** the gate assigns DF-GAN animal faces a face probability
  of **0.0002**, so it routes them to the CLIP expert, where the mixed-source
  CLIP probe scores only 0.391. The gate is not a reliable animal-face
  detector.
- **Decision:** keep local patch fusion as a **face-GAN-specific lead**; do
  not claim a general gated mixture. The 3-GAN fixed-FFHQ result remains the
  clean evidence. ImageNet generators (BigGAN/VQGAN/VQVAE) are already at
  CLIP .986–1.000 and gain nothing from patch fusion.

## 2026-10-18 — Zero-shot CLIP gate fixes the router

- **Action:** replaced the supervised face/object gate with a zero-shot CLIP
  semantic gate using prompts for human face, animal face, person, animal,
  object and scene. Its face probability is a label-free router; no fake
  labels or held-out generator labels are used.
- **Gate quality:** StyleGAN .970, StarGAN .978, DF-GAN .860, AFHQ .967;
  ImageNet .558, BigGAN .426, VQGAN .275, VQVAE .378. Face recall is high
  and object specificity is imperfect, so soft routing is preferable.
- **6-generator mixed LOGO:** patch macro .866, CLIP .784, supervised gate
  .843–.850, **zero-shot gate soft .910**, hard @0.7 .904.
- **Per generator (soft):** StyleGAN .795, StarGAN .822, DF-GAN .972,
  BigGAN .934, VQGAN .958, VQVAE .977. This preserves the face patch expert
  and most of the strong CLIP object performance.
- **Decision:** this is a positive **mixture-of-experts pilot**, not a
  universal detector. It has only six generators and must be replicated on
  the full 26-generator set.

## 2026-10-18 — DINO patch layer ablation

- **Action:** repeated the three-GAN fixed-FFHQ LOGO using patch statistics
  from DINOv2 layers 3, 6, 9 and 12, plus all four concatenated.
- **Result (StyleGAN, leak-free three-seed split):** .531 / .760 / .740 /
  **.768**; all layers .758. Layer 12 is best; earlier layers do not rescue
  StyleGAN. StarGAN was best with all layers (.923), and DF-GAN peaked at
  layer 9 (.987, but content-confounded).
- **Decision:** keep the last-layer 29-feature patch block; no multi-layer
  gain for the hard target.

## 2026-10-18 — Correction: real-image leakage in the first patch checks

- **Problem found:** the first patch 3-GAN/6-generator checks used the same
  real images (FFHQ/CelebA-HQ/AFHQ/ImageNet) in training and test. This
  inflated the RandomForest StyleGAN result to 0.941 and the early fusion
  numbers to 0.777/0.885/0.910. Those numbers are **not valid**.
- **Correct protocol:** split each group×condition cell into disjoint
  train/validation/test rows, repeated over three seeds. The patch expert,
  CLIP+DINO and the gate are fitted only on train rows; test reals are never
  seen during fitting.
- **Correct 3-GAN results (mean over 5 splits):**
  - StyleGAN: CLIP .623; patch-linear **.762**; patch-RF **.776**;
    linear fusion .743; RF fusion .743.
  - StarGAN: CLIP .647; patch-linear **.865**; patch-RF .709.
  - DF-GAN: CLIP .802; patch-linear .924; patch-RF .897.
- **Correct mixed 6-generator results:** CLIP .784, patch-linear .856,
  patch-RF .829, zero-shot-gated linear **.881**, gated RF .874.
- **Source controls (RF):** CelebA-HQ .580, AFHQ .458, ImageNet .600 when
  tested on StyleGAN vs FFHQ. The StyleGAN patch signal survives, but it is
  moderate, not a 0.94 solution.
- **Decision:** all summary documents now use the leak-free numbers. The
  single-split RF 0.941 is retained only as a diagnostic of the leakage.

## 2026-10-18 — DINO mean-token ablation (leak-free)

- **Action:** repeated the three-GAN fixed-FFHQ LOGO with the 384-d DINO mean
  token, the 29 patch statistics, and their concatenation.
- **Result:** StyleGAN patch .743, mean .675, patch+mean .692, CLIP .597;
  StarGAN patch .867, mean .911, **patch+mean .931**, CLIP .697; DF-GAN
  patch .913, mean .996, patch+mean .999.
- **Interpretation:** the mean token is strong for StarGAN/DF-GAN but not
  StyleGAN; the specialised patch statistics are what help the hardest
  target. Concatenation is not a universal gain.

## 2026-10-18 — Patch feature-group ablation

- **Action:** leak-free three-seed 3-GAN LOGO with feature groups: token-norm
  moments, covariance eigenvalues, pairwise similarity, adjacency smoothness,
  CLS similarity and local variation.
- **StyleGAN:** token-norm **.735**, covariance .706, similarity .674,
  adjacency .522, CLS .542, all .743. The hard-target cue is mostly the
  activation-scale/anisotropy of patch tokens, not local smoothness.
- **StarGAN:** only the full set reaches .867; no single group is enough.
  DF-GAN is dominated by similarity/covariance (content-confounded).

## 2026-10-18 — Low-level image-stat control

- **Action:** computed brightness, contrast, saturation mean/std, Laplacian
  variance, gradient energy and chroma-difference std for the 3,220-image
  subset; repeated the leak-free 3-GAN LOGO with these eight statistics.
- **StyleGAN:** low-level-only **.441**, patch **.743**, patch+low-level
  **.725**. Low-level statistics do not explain the patch cue.
- **Correlations with token-norm mean:** brightness .067, contrast −.143,
  saturation std −.298, Laplacian variance −.178, gradient energy −.153.
- **Decision:** the patch signal is not a simple brightness/contrast/sharpness
  proxy. It remains a genuinely token-structural (activation/anisotropy) cue.

## 2026-10-18 — Training-free token-norm check

- **Action:** evaluated individual patch statistics on the leak-free
  StyleGAN/FFHQ test rows without fitting a classifier.
- **Result:** `-token_norm_mean` alone gives **.707** (StyleGAN has lower mean
  token norm); token-norm kurtosis .679 and participation ratio .669. The full
  29-feature logistic probe is .762.
- **Interpretation:** the signal is simple and interpretable, not dependent on
  a large nonlinear head: StyleGAN’s DINO patch activations are lower-norm and
  more anisotropic than FFHQ’s.

## 2026-10-18 — Leak-free cross-GAN patch transfer

- **Protocol:** train on StyleGAN vs FFHQ train rows, test on StarGAN vs the
  disjoint FFHQ test rows (and vice versa). All group×condition splits are
  disjoint, five seeds.
- **Patch-only:** StyleGAN→StyleGAN .819, →StarGAN **.867**, →DF-GAN .950;
  StarGAN→StyleGAN .757, →DF-GAN .666; DF-GAN→StyleGAN .608.
- **Patch+mean:** StyleGAN→StyleGAN .942, →StarGAN **.940**, →DF-GAN .993;
  StarGAN→StyleGAN .696, →DF-GAN .980.
- **CLIP comparison:** StyleGAN→StarGAN .638, StarGAN→StyleGAN .585.
- **Interpretation:** a StyleGAN-seeded patch/mean detector transfers to
  StarGAN at .94, far above CLIP. The reverse direction is weaker (.70–.76),
  and DF-GAN is content-confounded (AFHQ animals vs FFHQ humans). The clean
  face result is StyleGAN→StarGAN; this is a real shared GAN-face cue, not a
  source overlap.
- **Native-source check:** StyleGAN/FFHQ → StarGAN/CelebA-HQ (both fake and
  real source change) still gives patch .788 and patch+mean **.897**;
  reverse StarGAN/CelebA-HQ → StyleGAN/FFHQ is .733/.516. The forward
  StyleGAN-teacher transfer survives a real-source change, though it drops
  from the fixed-FFHQ .867/.940.
- **Real-real source control:** the StyleGAN/FFHQ-trained classifier tested
  on FFHQ vs CelebA-HQ reals gives patch **.475**, patch+mean .514, CLIP
  .520. It is not a human-source classifier, which supports the
  StyleGAN→StarGAN transfer as a GAN cue rather than a source effect.

## 2026-10-18 — StyleGAN-seeded detector on OpenFake

- **Action:** trained patch, DINO mean and patch+mean on WildFake
  StyleGAN/FFHQ (proper 80/20 split) and tested the untouched OpenFake 1,250
  test images.
- **Result:** patch **.511**, DINO mean .544, patch+mean .468 — at or below
  chance.
- **Interpretation:** the StyleGAN patch cue does not transfer to modern
  diffusion at all. The mechanism is GAN-face-specific, not a universal
  generated-image cue.

## 2026-10-19 — PatchHead-style attention head (small-data control)

- **Action:** cached full 256×384 DINO patch tokens for the 3,220-image
  subset and trained a small attention-pooling head on frozen tokens.
- **3-GAN LOGO:** StyleGAN .646, StarGAN .803, DF-GAN .997. The hard face
  targets are worse than the 29-feature probe (.762/.865); validation AUROC
  reached 1.0 while test StyleGAN was .646, i.e. severe overfitting.
- **Cross-GAN:** StyleGAN→StarGAN .854, StarGAN→StyleGAN .559; the hand
  statistics are .867/.757.
- **Interpretation:** PatchHead-style learned spatial heads need their
  large-scale training regime/LoRA; a small head on 840 samples does not
  beat the hand-built statistics. This prevents overclaiming “learned patch
  tokens” as a free improvement.

## 2026-10-19 — DF-GAN content control: reject the apparent transfer

- **Observation:** StyleGAN/FFHQ → DF-GAN/AFHQ patch reached .996, and
  StarGAN/CelebA → DF-GAN/AFHQ reached .960. This looked like a cross-species
  GAN cue.
- **Real-real control:** train a patch classifier on FFHQ vs AFHQ reals and
  test on DF-GAN vs AFHQ. It gives **.041** (the opposite direction): DF
  fakes are placed on the human/FFHQ side while real AFHQ images are the
  animal side. The apparent transfer is a content effect, not a clean GAN
  artifact.
- **Decision:** DF-GAN is removed from the clean positive evidence. The clean
  cross-GAN result is StyleGAN↔StarGAN, where both sides are human faces and
  the real source is fixed to FFHQ.

## 2026-10-19 — OpenFake Reddit target calibration

- **Action:** trained the CLIP+DINO probe on core train, split Reddit into
  target calibration/test halves, and compared raw scores, temperature
  scaling and isotonic regression with 10/30/50% of the calibration half.
- **Raw:** AUROC .812, ECE .254, Brier .225, FPR 4.23%, TPR 36.8%.
- **Temperature:** AUROC unchanged, ECE .272, Brier .202, FPR 4.17%,
  TPR 36.1%.
- **Isotonic:** ECE **.051**, Brier .130, but AUROC .799, FPR **7.48%**,
  TPR 44.2%.
- **Interpretation:** target calibration fixes confidence but not ranking or
  tail FPR. Reddit’s real-image heterogeneity remains a deployment blocker;
  a small labeled target set is not enough to make a 1% nominal FPR true.

## 2026-10-19 — Canonical 128/JPEG90 patch control

- **Action:** re-extracted the 29 patch statistics after resizing every image
  to 128×128 and applying JPEG quality 90, matching the CLIP pipeline.
- **Result (five leak-free seeds):** StyleGAN patch .730 linear / **.766 RF**
  versus CLIP .623 (native patch was .762/.776); StarGAN .820 versus CLIP
  .647; DF-GAN .940 (content-confounded). Mixed-six: patch .819, CLIP .784,
  zero-shot-gated **.854** (gate also recomputed on canonical images).
- **Cross-GAN canonical:** StyleGAN/FFHQ → StarGAN/FFHQ is .823 (native
  .867); with StarGAN’s native CelebA-HQ reals, .762 (native .788). Reverse
  StarGAN→StyleGAN is .718/.707. The cross-GAN cue survives the shared
  container, with a .02–.05 loss.
- **Interpretation:** the patch cue survives the shared container, so it is
  not just native resolution/JPEG history. It loses some strength (roughly
  .03–.05 AUROC), and the gated mixture remains above CLIP after
  canonicalization.

## 2026-10-19 — Object-domain transfer is content-confounded

- **Observation:** patch/mean trained on BigGAN/ImageNet transferred to
  VQGAN/ImageNet and VQVAE/ImageNet at .87–.98 (canonical also .88–.95).
- **Real-real control:** the same BigGAN/ImageNet probe tested on ImageNet
  vs church/celebahq/afhq reals reaches .809/.995/.981. It is strongly
  sensitive to content/source, so the object-domain transfer cannot be
  counted as a general GAN cue.
- **Decision:** keep the clean evidence to human faces with a fixed real
  source (StyleGAN↔StarGAN). Object-generator results are reported only as
  content-confounded diagnostics.

## 2026-10-19 — Patch + spectral combination

- **Action:** concatenated the 29 patch-token statistics with the 28 spectral
  residual features and repeated the leak-free three-GAN LOGO (five seeds).
- **Result:** StyleGAN .740 (patch alone .762), StarGAN .870 (.865), DF-GAN
  .877 (.924). Spectral-only was .616/.707/.627.
- **Decision:** no meaningful complementarity; the spectral block adds noise
  to the hard target. Reject the combination.

## 2026-10-19 — CLIP patch-token representation comparison

- **Action:** repeated the leak-free three-GAN LOGO with statistics from CLIP
  ViT-B/32’s 7×7 patch tokens instead of DINOv2’s 16×16 tokens.
- **Result:** StyleGAN .678 linear/.656 RF (DINO .762/.776); StarGAN .853
  (DINO .865); DF-GAN .599/.657 (content-confounded); mixed-six gate .848
  (DINO .881).
- **Interpretation:** the StyleGAN cue is not generic to any ViT patch
  representation; DINOv2’s local token structure is materially better. CLIP
  patch tokens remain useful for StarGAN but do not rescue the hardest target.

## 2026-10-19 — GenImage patch probe: ADM/GLIDE fail

- **Action:** extracted the same 29 DINO patch statistics from the cached
  128×128 GenImage pixels (3 shards × 800 real/BigGAN/ADM/GLIDE) and repeated
  same-shard and pooled random re-shard training.
- **Same-shard patch:** ADM .464/.663/.575; GLIDE .799/.595/.576. CLIP on the
  same protocol was ADM .758/.876/.495 and GLIDE .912/.923/.811.
- **Pooled random re-shard:** patch ADM .623 / GLIDE .641; CLIP .829 / .905;
  fusion .819/.897, i.e. no patch gain.
- **Interpretation:** the patch cue does not transfer to GenImage ADM/GLIDE.
  Combined with the OpenFake result (.511), this confirms that it is a
  GAN-face-specific signal, not a general generated-image artifact.

## 2026-10-19 — GenImage DINO mean-token control

- **Action:** repeated the same GenImage protocol with the 384-d DINO mean
  token instead of the 29 patch statistics.
- **Same-shard:** ADM .584/.933/.372; GLIDE .837/.861/.639.
- **Pooled random re-shard:** ADM **.695**, GLIDE **.806**.
- **CLIP comparison:** pooled ADM .829 / GLIDE .905.
- **Interpretation:** the mean token is also unstable and below CLIP on the
  pooled protocol. The failure is not a bad patch-statistic choice; the DINO
  representation itself does not carry the ADM/GLIDE cue that CLIP does.
- **Patch+mean combination:** same-shard ADM .708/.886/.482; GLIDE
  .906/.926/.771. It helps over patch-only but is not stable and does not
  beat CLIP (.758/.876/.495 and .912/.923/.811).

## 2026-10-19 — GenImage CLIP patch-token control

- **Action:** repeated the GenImage protocol with CLIP ViT-B/32 7×7 patch
  statistics.
- **Result:** same-shard ADM .497/.623/.343; GLIDE .775/.503/.533; pooled
  **ADM .515 / GLIDE .599**. Concatenating with CLIP changes pooled results to
  .831/.900, i.e. no meaningful gain.
- **Interpretation:** the failure is not specific to DINO patch statistics;
  neither DINO nor CLIP patch-token statistics transfer to GenImage
  ADM/GLIDE. The patch-token cue remains a face-GAN finding, not a general
  generated-image mechanism.

## 2026-10-19 — Real-only feature standardization

- **Action:** fitted the patch-feature scaler on real training rows only,
  then trained the same logistic probe, to test whether source-scale removal
  improves transfer.
- **Result (five leak-free seeds):** StyleGAN .764, StarGAN .863, DF-GAN
  .924, essentially identical to the combined scaler (.762/.865/.924).
- **Decision:** no gain; the normalization is not the missing mechanism.

## 2026-10-19 — DINOv2-base capacity check

- **Action:** repeated the local patch statistics with DINOv2-base (86M)
  instead of DINOv2-small (22M), on the WildFake subset, OpenFake and
  GenImage.
- **WildFake proper split:** StyleGAN .837 linear/.823 RF (small .762/.776);
  StarGAN .803/.734 (small .865/.709); DF-GAN .901/.829. Mixed-six patch
  .913, gated .913; canonical StyleGAN .810, StarGAN .793, mixed gate .896.
- **Source controls:** base patch real-real FFHQ vs CelebA-HQ .397, AFHQ
  .486, ImageNet .464; not a source classifier.
- **Cross-GAN:** StyleGAN→StarGAN .696, StarGAN→StyleGAN .746; the base
  model is more StyleGAN-specific, not a better shared direction.
- **OpenFake:** patch .813 (new-family .668), mean .870 (.839), CLIP .925
  (.844), patch+CLIP .927/.849; no real gain.
- **GenImage:** pooled patch .697/.670, CLIP .829/.905, fusion .841/.908;
  same-shard remains unstable.
- **Canonical cross-control:** StyleGAN→StarGAN fixed FFHQ .688, native
  CelebA-HQ .738; reverse .646; real-real source controls .417–.462. The
  base cue is not a source classifier, but it is more StyleGAN-specific
  than the small-model cue.
- **Interpretation:** scaling the frozen backbone raises the GAN-face cue
  substantially but does not turn it into a diffusion detector. Model
  capacity is a real lever, not the missing general mechanism.

## 2026-10-18 — OpenFake patch-token cross-check

- **Action:** extracted the same 29 DINO patch statistics for the local 1,250
  core-train + 1,250 test OpenFake images and compared patch, DINO mean,
  CLIP+DINO and patch+CLIP.
- **Result:** patch pooled **.732** (new-family .648), DINO mean .877
  (new-family .820), CLIP **.925** (new-family .844), patch+CLIP .925
  (new-family .847). A single training-free `-token_norm_mean` is only
  **.503**, near chance. Patch adds nothing to CLIP on modern diffusion.
- **Interpretation:** the patch-token cue is **GAN-face-specific**, not a
  general AI-image detector. This is consistent with the WildFake mixed-six
  result and rules out the “patch tokens are a universal fix” story.

## 2026-10-18 — Why GAN faces are hard: source/content collapse

- **Action:** computed each fake generator’s nearest real-source centroid in
  CLIP, DINO and concatenated spaces, and trained a real-source classifier on
  real images only.
- **Result:** real-source cross-validation accuracy was **0.932**.
  StyleGAN’s nearest source was **FFHQ** in both CLIP and DINO; StarGAN’s was
  **CelebA-HQ**; DF-GAN’s was **AFHQ**. Most diffusion generators were nearest
  to LAION-5B or ImageNet.
- **Interpretation:** the GAN faces are not far from every real manifold; they
  sit on the exact real source used to train them. A detector that relies on
  source/content cues has no signal left. This is why the next GAN test must be
  content- and source-matched (FFHQ vs StyleGAN), not just class-balanced.

## 2026-10-18 — Cross-GAN transfer matrix

- **Action:** paired each GAN with its source-matched reals (StyleGAN/FFHQ,
  StarGAN/CelebA-HQ, DF-GAN/AFHQ, BigGAN/GigaGAN/GALIP/ImageNet), trained a
  CLIP+DINO probe on one pair and tested every other pair, five seeds.
- **In-domain:** diagonal AUROC 0.969–1.000.
- **Cross-GAN:** StyleGAN→StarGAN 0.735, →DF-GAN 0.764, →GALIP 0.422,
  →GigaGAN 0.362, →BigGAN 0.561. StarGAN→StyleGAN 0.598,
  →GigaGAN 0.262. BigGAN→StyleGAN 0.422, →DF-GAN 0.548.
- **Exception:** BigGAN/GALIP/GigaGAN transfer among themselves at
  0.80–0.96, consistent with shared ImageNet-style content cues.
- **Interpretation:** there is no universal GAN artifact direction in the
  CLIP+DINO representation. Several cross-GAN values are below chance, meaning
  the learned “fake” direction reverses on another generator. A GAN detector
  must be trained with broad GAN coverage or use a genuinely process-level
  measurement; one-GAN transfer is not enough.

## 2026-10-18 — Representation ablation under LOGO

- **Action:** repeated the 26-generator leave-one-out with CLIP-only,
  DINO-only and concatenated features.
- **Result:** macro AUROC CLIP-only **0.9244**, DINO-only **0.8606**,
  concatenated **0.9346**. GAN subsets were **0.8118 / 0.7766 / 0.8421**;
  diffusion subsets **0.9604 / 0.8807 / 0.9634**.
- **Worst cases:** CLIP-only StyleGAN 0.470; DINO-only StarGAN 0.507;
  concatenated StyleGAN 0.532.
- **Interpretation:** CLIP carries most of the diffusion signal, DINO adds a
  small amount, and neither representation solves GAN faces. This rules out
  “just use the other frozen encoder” as the missing mechanism.

## 2026-10-18 — Paired confidence intervals for the Kaggle leaveout

- **Action:** treated the five seed runs as paired replicates and added
  t-based 95% intervals for the all-others minus BigGAN-only gain.
- **JPG96 gains:** SD1.4 **+0.329 [0.297, 0.360]**, SD1.5 +0.313
  [0.282, 0.344], Wukong +0.317 [0.282, 0.351], MidJourney +0.434
  [0.383, 0.484], GLIDE +0.113 [0.097, 0.128], VQDM +0.052
  [0.037, 0.068]. All six were positive in 5/5 seeds.
- **ADM exception:** the gain was **−0.014 [−0.020, −0.007]**, also 0/5
  seeds. Adding other generators does not help ADM on this package.
- **BigGAN row is not a held-out comparison:** when BigGAN is the held-out
  generator, the “BigGAN-only” arm trains on the test generator itself. That
  row is an in-domain upper bound and is excluded from the held-out claims.
- **PNG replication:** the same six positive gains and the negative ADM gain
  reproduce; see `results/kaggle_ci.json`.

## 2026-10-19 — Full 30k patch run and adjacency correction

- **Action:** completed the full WildFake 30k DINO patch-feature cache,
  downloaded and validated 30,000 rows against CLIP group/condition/label
  tables. Replaced the old `adj_h` implementation, which had multiplied token
  vectors across feature dimensions instead of spatial neighbours. A separate
  GPU job recomputed corrected horizontal/vertical adjacency and merged it
  into `kaggle_outputs/wildfake_patch_features_corrected.npz`.
- **Local correction check:** on the 3,220-row token subset, corrected
  StyleGAN linear was `.797` versus `.762` for the old cache; StarGAN was
  `.860` versus `.865`. The correction is real but not a universal gain.
- **Full 30k, 5 seeds:** patch LOGO macro `.841`, GAN `.777`, StyleGAN
  `.650`, StarGAN `.538`; CLIP+DINO `.935/.838/.535/.669`; patch RF
  (one seed) macro `.882`, GAN `.849`. The earlier three-GAN patch lead did
  not scale.
- **Feature ablation:** `norm1` (only token-norm mean) `.799` macro; top-4
  `.799`; no similarity block `.819`; all 29 `.841`. Full performance is not
  a single universal token-norm statistic.
- **Condition holdout:** same-generator StyleGAN/FFHQ patch `.852`, DINO mean
  `.944`, CLIP `.944`; StarGAN/CelebA-HQ `.94/1.0/1.0`. These are in-domain
  transformation controls, not unseen-generator results.

## 2026-10-19 — WildFake mean+CLIP fusion is source-confounded

- **Action:** trained DINO mean-token and CLIP probes with group×condition
  splits, three or five seeds; compared all-real, nearest-source,
  source-only, and same-source matched LOGO protocols.
- **Full results:** DINO mean `.930` macro / `.860` GAN; CLIP `.935/.838`;
  50:50 fusion `.951/.871`. Nearest-source matched versions were `.880`,
  `.904`, `.926`.
- **Source control:** training a real-only matched-source classifier and
  applying it to heldout fakes vs matched reals gave `.734` macro for fusion.
  DDPM reached source-control `.95` with detector `.98`; OriginalSD likewise
  saturated. The fusion is therefore not clean process evidence.
- **External transfer:** WildFake-trained patch/DINO-mean/CLIP/CLIP+mean on
  OpenFakeTiny were `.691/.774/.823/.846`, with Reddit CLIP `.599`.
  GenImage ADM/GLIDE CLIP was `.885/.872`, DINO mean `.633/.661`, patch
  `.659/.432`; fusion was lower than CLIP. The mean/patch gain is
  WildFake-specific; CLIP is the only externally stable backbone.
- **Full native-source cross-GAN:** StyleGAN/FFHQ→StarGAN/CelebA-HQ
  patch/mean/CLIP `.868/.901/.758`; reverse `.779/.694/.587`. A real-only
  FFHQ-vs-CelebA-HQ source classifier reached only `.43–.64` on the same
  test pairs, so this is a credible asymmetric human-face cue, not source
  identity alone. It still does not generalize to the full generator set.
- **Routing negative:** validation-selected mean/CLIP disagreement routing
  chose the all-average branch for every held-out generator (threshold grid
  collapsed to `1.01`), so its full-26 result is identical to 50:50 fusion.
  A source-conditioned route also fell back to average for every source.
  The disagreement between these two probes is not a usable per-image
  routing signal here.
- **Canonical mean subset:** on the 3,220-row local cache, native mean was
  `.686/.919/.989` for StyleGAN/StarGAN/DF-GAN; 128×128 JPEG90 mean was
  `.667/.880/.961`, while CLIP was `.623/.647/.802`. The mean signal is
  partly container-dependent but does not vanish.
- **Unseen generator + held-out condition:** for each heldout generator,
  trained on all other fake generators plus only its matched real source,
  excluding the test transform condition. Three seeds gave mean/CLIP/fusion
  macro `.907/.938/.946` (GAN `.851/.875/.892`), StyleGAN `.801/.717/.793`,
  StarGAN `.556/.731/.668`. The real-only source CLIP control remained
  `.766`, so this is a strong matched-content cue, not proof that the
  classifiers rely only on generation process.
- **Shuffle sanity check:** permuting the training labels within the same
  LOGO folds reduced mean/CLIP/fusion macro to `.480/.498/.490`, so the
  positive results are not coming from an indexing or score-direction bug.

## 2026-10-19 — Independent StyleGAN3 face package

- **Data:** Kaggle `troykueh/real-vs-fake-faces-stylegan3`, 20,000 images
  (10,000 fake + 10,000 real), with metadata; features extracted directly
  from the zip without expanding image files into the workspace.
- **WildFake-trained transfer:** CLIP `.669`, DINO mean `.686`, 50:50
  fusion `.708`; all seeds were stable to roughly `.003`.
- **In-package control:** random-split training on StyleGAN3 itself gave
  CLIP `.993`, DINO mean `.973`, fusion `.993`.
- **Interpretation:** the face cue is highly separable within the package
  but does not transfer from WildFake to a new StyleGAN3 source. This is a
  stronger warning than an ordinary in-domain benchmark and argues against
  calling the WildFake fusion a general StyleGAN detector.

## 2026-10-19 — Low-norm DINO token mean pilot

- **Action:** sorted DINO patch tokens by their norms and averaged the
  lowest 8/16/32 tokens per image; compared local 11-group LOGO and transfer
  to the independent StyleGAN3 package.
- **Local LOGO:** low32 macro .880 (mean .889, CLIP .794); StyleGAN .704,
  StarGAN .811. Low-token averaging is not a better seen-generator probe,
  but it is a different mechanism.
- **StyleGAN3 transfer:** low32 **.849** (low16 .842, low8 .835) versus
  mean .759 and CLIP .761 when trained on the same local subset.
- **Source control:** FFHQ/CelebA-HQ real-only probes are .587/.377 for
  low32, so the external transfer is not obviously source identity.
- **Next:** full 30k low-token extraction is running on Kaggle CPU; only
  then can this become a full-data claim.
- **Diffusion external control:** a WildFake `token_norm_mean` probe on the
  OpenFake modern-generator test is only `.497` (three seeds), while the
  broader five-stat norm block is `.474`. The low-token/norm direction is
  GAN-face-specific, not a modern-diffusion mechanism.
- **Shuffle control:** permuting training labels within the same 11-group
  LOGO folds gives low32 macro `.460 ± .012`.
- **Selection control:** at k=8/16/32/64, low-norm token means are
  `.869/.876/.880/.887`; high-norm means are `.834/.834/.836/.853`.
- **GenImage diffusion control:** on 200 real ImageNet and 200 fake ADM/
  GLIDE images, low32 is `.433` for ADM and `.319` for GLIDE (pooled .376);
  uniform mean is .496. The GAN-face low-token cue does not transfer.
- **ProGAN external control:** on 200 real/200 fake ProGAN images, low32 is
  `.884 ± .024` and uniform mean `.936 ± .012`. It transfers across this GAN
  sample but does not beat the uniform mean.

## 2026-10-19 — Full low-token verdict

- **Action:** pulled the completed 30k low8/16/32 cache and ran five-seed
  LOGO with all-real, matched-real, same-source, and source-only controls.
- **All-real/matched:** low8 .902/.829, low16 .907/.838, low32 .911/.846;
  uniform mean .930/.880; CLIP .935/.904.
- **Key generators:** low32 StyleGAN/StarGAN .707/.581; mean .730/.597;
  CLIP .535/.669.
- **Verdict:** the local low-32 pilot did not replicate as a superior
  full-data mechanism. It remains useful only as an auxiliary GAN-side
  diagnostic and an example of why local pilot gains must be checked on the
  full split.

## 2026-10-19 — Storage cleanup

- Removed re-downloadable StyleGAN3 zip (2.0GB), OpenFake raw parquet
  (2.3GB), the local WildFake raw subset, a stale WildFake shard and large
  raw-pixel caches. The old incorrect full patch cache was replaced by a
  symlink to the corrected cache.
- Retained compact feature NPZ caches, JSON results, scripts, manifests and
  the separate StyleGAN3 feature cache; workspace usage dropped from about
  6.5GB to 1.2GB. Removed files are in the system Trash and remain
  recoverable until Trash is emptied.
- After the full low-token verdict, the superseded 562MB local token cache
  was also moved to Trash; workspace usage is now about 0.95GB.

## 2026-10-19 — Full native vs canonical DINO mean

- **Action:** completed the canonical 128×128 JPEG90 DINO mean cache for all
  30k WildFake rows and reran LOGO with the same five seed splits.
- **All-real:** native mean .930, canonical mean .913; CLIP .935; native
  fusion .951, canonical fusion .943.
- **Matched real:** native/canonical mean .880/.838; native/canonical fusion
  .926/.908.
- **Canonical source control:** matched canonical fusion .908; real-only
  source control .745. Canonicalization does not remove the source confound.
- **Interpretation:** the mean-token cue loses some strength under a shared
  container but does not disappear. Container confound is not the whole
  story; source/content still explains a substantial part.

## 2026-10-19 — Diffusion-prior job correction

- **Failure:** the first `wildfake_diffusion` run failed immediately with an
  HF 401 while loading `stabilityai/stable-diffusion-2-1-base`; that repo is
  gated and no HF token was supplied to the Kaggle job. This is an
  infrastructure failure, not a result.
- **Fix:** switched the pilot to the public
  `CompVis/stable-diffusion-v1-4` checkpoint and re-pushed the kernel.
