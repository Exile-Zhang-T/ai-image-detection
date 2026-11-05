# State

Updated: 2026-10-19

## Phase status

The broad low-level mechanism screen is complete. The external-validation phase
is also complete for GenImage, OpenFakeTiny and WildFake. The registry now has
44 entries. The strongest positive result is multi-generator data diversity
for unseen diffusion models; the strongest negative boundary is high-quality
GAN faces.

The full 30,000-row WildFake cache is now complete. The earlier three-GAN local
patch lead did **not** become a universal GAN detector at full scale: corrected
patch-logistic LOGO macro is .841 (GAN .777, StyleGAN .650, StarGAN .538),
while CLIP LOGO is .935 (GAN .838). A DINO mean-token probe plus CLIP gives
macro .951 all-real and .926 against nearest-real-source tests, but the
same-source control still exposes a large source/content component, and the
fusion does not transfer consistently to GenImage or OpenFake.

Storage was reduced from roughly 6.5 GB to 0.95 GB by removing re-downloadable
raw OpenFake/StyleGAN3 data, the local WildFake image subset, a stale raw
parquet shard, large raw-pixel caches and the superseded local token cache;
compact feature caches, JSON results, scripts and the manifest were retained.
`scripts/verify_artifacts.py` passes all 19 current artifact checks. The
consolidated phase report is `PHASE_REPORT_2026-10-19.md`.

## Current focus

1. WildFake diffusion-prior residual pilot (Kaggle, queued).
2. Decide whether the remaining gap needs a new measurement device or only
   broader generator coverage; do not retry the demoted low-token probe.
3. Preserve the full low-token and canonical negative/control artifacts.
4. Keep the GAN blind spot, real-world OOD calibration and selective
   prediction separate from the “another classifier head” trap.

## Established findings

- **Original GenImage shard split is confounded.** Real-only features identify
  shards at AUROC 0.998–1.000; pooled random re-sharding recovers ADM/GLIDE to
  0.877/0.866.
- **Clean multi-generator diversity is real.** Kaggle eight-generator held-out
  gains (5 seeds): SD1.4 +0.329 [0.297, 0.360], SD1.5 +0.313, Wukong +0.317,
  MidJourney +0.434, GLIDE +0.113, VQDM +0.052. ADM is the exception
  (−0.014 [−0.020, −0.007]). The BigGAN row is an in-domain upper bound, not a
  held-out comparison.
- **Container robustness.** PNG and JPEG96 versions and cross-container
  training/testing preserve the gain.
- **OpenFakeTiny full cache:** 2,500 train / 1,250 test; pooled AUROC
  0.9585 ±0.0048. Seen-family versions 0.965 (543 fakes), genuinely new
  families 0.904 (66 fakes). Reddit OOD AUROC 0.824; at a 1% core-real
  threshold, Reddit real FPR 4.52% and fake recall 44.1%.
- **Target calibration is confidence-only:** on Reddit, isotonic cuts ECE
  .254→.051 but AUROC .812→.799 and 1%-nominal FPR 4.2%→7.5%; temperature
  scaling leaves ECE at .272.
- **WildFake 26-generator leave-one-out:** macro 0.9346 ±0.0992; diffusion
  0.963, GAN 0.842, other 0.959. StyleGAN 0.532, StarGAN 0.685. At a
  validation-fixed 1% FPR, StyleGAN recall is 1.8%.
- **Full WildFake patch probe (corrected cache):** 5 seeds, proper
  group×condition splits, 30k rows: corrected 29-stat logistic macro .841,
  GAN .777, StyleGAN .650, StarGAN .538. The local 3-GAN result (.762/.865)
  was a selected subset and is not a full-set law. A source-matched LOGO probe
  is .776; CLIP is .935 on the same protocol. The corrected horizontal
  adjacency column raised the local five-seed StyleGAN result from .762 to
  .797, but did not rescue StarGAN.
- **Full WildFake mean-token fusion:** DINO mean all-real LOGO .930 / matched
  .880; CLIP .935 / .904; 50:50 late fusion .951 / .926 (5 seeds). With
  training restricted to the matching real source and all other fakes, fusion
  is .941 macro (GAN .889), but the real-only source control is .734, and
  per-generator source controls reach .95 for some diffusion groups. The
  positive result is therefore not clean process evidence. The nearest-source
  map is a training-only content heuristic; DF-GAN maps to ImageNet because
  its AFHQ animal content is heterogeneous in CLIP space, so DF-GAN remains
  diagnostic only.
- **External transfer of the WildFake probes:** on OpenFakeTiny's 16 modern
  test generators, WildFake-trained patch / DINO mean / CLIP / CLIP+mean
  concatenation are .691 / .774 / .823 / .846; Reddit AUROC is .599. On two
  GenImage shards, ADM/GLIDE CLIP is .885/.872, DINO mean .633/.661, patch
  .659/.432, and fusion .794/.802. The CLIP backbone transfers; the local
  mean/patch fusion does not.
- **Condition holdout is only an in-domain control:** with the same generator
  present in training, leave-one-condition-out StyleGAN/FFHQ patch is .852,
  mean .944, CLIP .944; StarGAN/CelebA-HQ is .94/1.0/1.0. This shows
  transformation robustness, not unseen-generator generalization.
- **Full native-source cross-GAN transfer:** StyleGAN/FFHQ→StarGAN/CelebA-HQ
  is patch **.868**, DINO mean **.901**, CLIP **.758**; reverse is
  **.779/.694/.587**. A real-only FFHQ-vs-CelebA-HQ source classifier is
  .43–.64 on the same pairs, so this is a credible asymmetric human-face cue,
  but it is not a universal GAN mechanism.
- **Unseen generator + held-out condition:** with only the matched real source
  in training, 3 seeds give mean/CLIP/fusion macro **.907/.938/.946** (GAN
  .851/.875/.892); StyleGAN .801/.717/.793, StarGAN .556/.731/.668. A
  source-only CLIP control is still **.766**, so this is strong evidence for
  a content-matched cross-generator cue, not a clean process-only detector.
- **Independent StyleGAN3 external test:** on 10k real + 10k StyleGAN3
  faces, a WildFake-trained CLIP/mean/fusion probe is **.669/.686/.708**;
  within the same StyleGAN3 package, random-split training reaches
  **.993/.973/.993**. The near-perfect in-package result does not transfer
  across data sources.
- **Low-norm DINO token mean pilot:** local 11-group LOGO is .880
  (mean .889, CLIP .794); low32 reaches .704 StyleGAN / .811 StarGAN.
  External StyleGAN3 transfer is **.849** versus .759 mean and .761 CLIP;
  FFHQ/CelebA-HQ source controls are .59/.38. The full 30k replay is complete
  and demoted the local pilot; do not treat it as an accepted mechanism.
  A token-norm probe on OpenFake modern generators is only .497, so it is
  not a diffusion detector. A shuffled-label low32 control is .460 ± .012.
  Low-norm token selection beats high-norm selection (.880 vs .836 at k=32).
  GenImage ADM/GLIDE low32 is only .433/.319; ProGAN external is .884
  versus mean .936.
- **Full low-token verdict:** low8/16/32 all-real macro **.902/.907/.911**,
  matched **.829/.838/.846**; uniform mean **.930/.880**, CLIP **.935/.904**.
  Low32 StyleGAN/StarGAN **.707/.581** versus mean **.730/.597**. The local
  pilot did not replicate as a superior full-data mechanism; keep only as an
  auxiliary GAN-side diagnostic.
- **Full native-vs-canonical mean:** native mean all-real/matched
  **.930/.880**, canonical mean **.913/.838**; native fusion .951/.926,
  canonical fusion **.943/.908**. Container loss is real but does not
  remove the mean-token signal.
- **Canonical matched-source control:** canonical fusion is .908 on matched
  data, while the real-only source control is .745; canonicalization reduces
  the container effect but does not remove the source/content confound.
- **Shuffle sanity check:** permuting training labels within the same LOGO
  folds drops mean/CLIP/fusion macro to **.480/.498/.490**, ruling out a
  label-index or score-direction bug.
- **Canonical mean subset control:** on the 3,220-row cache, native mean
  StyleGAN/StarGAN/DF-GAN is .686/.919/.989; canonical 128/JPEG90 is
  .667/.880/.961 (CLIP .623/.647/.802). Container loss is real but does not
  erase the mean-token signal.
- **Why GAN faces fail:** the nearest real source for StyleGAN is FFHQ, for
  StarGAN CelebA-HQ, and for DF-GAN AFHQ; a real-source classifier reaches
  0.932 accuracy. Content-matched cross-GAN transfer is mostly below 0.8 and
  sometimes below chance; there is no shared GAN direction in CLIP+DINO.
- **Few-shot coverage is generator-dependent:** DF-GAN reaches 0.962 with
  k=2, StarGAN 0.941 with k=20, but StyleGAN is 0.723 at k=100, 0.800 at
  k=200 and 0.819 at k=400 (base 0.532).
- **Local DINO patch tokens are a moderate lead:** leak-free group×condition
  split, 5 seeds, fixed FFHQ: StyleGAN patch **.762 linear/.776 RF** vs CLIP
  **.623**; StarGAN .865 vs .647. Fusion is not better than patch alone.
  RF source controls on StyleGAN are .46–.60; cross-real transfer is
  .797–.935. The earlier .777/.885/.941 numbers were leakage-inflated and
  are retracted. This is the selected 3-GAN subset; the full 26-generator
  result above is .650/.538 and is not accepted as a general detector.
- **Patch is GAN-face-specific:** OpenFake patch is .732, DINO mean .877,
  CLIP .925, patch+CLIP .925; new-family patch .648 vs CLIP .844. It is not
  a universal AI-image detector.
- **GenImage ADM/GLIDE fail:** same-shard patch .464–.663 (ADM) and
  .576–.799 (GLIDE); pooled .623/.641 vs CLIP .829/.905. No diffusion
  transfer; DINO mean .695/.806, CLIP patch .515/.599.
- **Object-domain transfer is content-confounded:** BigGAN→VQGAN looks like
  .978, but the same probe separates ImageNet from church/CelebA-HQ/AFHQ
  reals at .81–.995. Only the fixed-human-source StyleGAN↔StarGAN result is
  counted as clean.
- **StyleGAN-seeded transfer works:** StyleGAN→StarGAN patch .867 /
  patch+mean **.940** vs CLIP .638; native CelebA-HQ source still .788/.897.
  Reverse .757/.696 vs .585. DF-GAN
  .950/.993 is animal-content confounded; a real-real FFHQ-vs-AFHQ
  classifier scores .041 on the same DF/AFHQ split, so DF is excluded.
  A real-real FFHQ-vs-CelebA safety check gives patch .475/.514 versus
  CLIP .520, so the human-face transfer is not a source classifier.
- **No modern-diffusion transfer:** StyleGAN-seeded patch on OpenFake is
  .511 (mean .544, patch+mean .468), at/below chance. The cue is GAN-face
  specific.
- **Canonicalization control passes:** at 128×128 JPEG90, StyleGAN patch is
  .730/.766, StarGAN .820, and the mixed-six gate .854; the signal is not
  just native resolution, though it loses .03–.05 AUROC. Cross-GAN
  StyleGAN→StarGAN is .823/.762 and reverse .718/.707.
- **DINOv2-base is a capacity lever:** StyleGAN rises to **.837/.823**,
  mixed patch .913, canonical .810/.896; source controls .40–.49. OpenFake
  is still .813 vs CLIP .925, GenImage pooled .697/.670. Capacity helps the
  face-GAN cue, not diffusion. Canonical cross StyleGAN→StarGAN is
  .688/.738 and source controls .417–.462; the base cue is more
  StyleGAN-specific.
- **Small attention head overfits:** a PatchHead-style head on 840 samples
  reaches validation 1.0 but test StyleGAN .646 / StarGAN .803, below the
  hand-built 29-feature probe; PatchHead-scale training is required.
- **Zero-shot semantic routing is a modest pilot:** mixed 6-generator
  leak-free split gives patch macro .856, CLIP .784, gated linear **.881**.
  Per generator: StyleGAN .785, StarGAN .776, DF-GAN .964, BigGAN .908,
  VQGAN .911, VQVAE .943. Still only six generators.
- **Real-only one-class detection fails:** Mahalanobis 0.403, kNN 0.428,
  IsolationForest 0.446, versus supervised 0.963.
- **Spectral/noise-residual features are weak:** OpenFake 0.650 PNG / 0.669
  JPEG, fusion +0.0006, real-source control 0.804; WildFake LOGO 0.749,
  fusion 0.9363 vs CLIP 0.9346, StyleGAN 0.536 vs 0.532. Rejected as a GAN
  fix.
- **CLIP/DINO disagreement is useful for triage, not repair:** error-detection
  AUROC 0.78–0.81; at 50% coverage TPR@1% FPR 0.72–0.79 versus 0.44–0.55 full;
  retained StyleGAN errors still 77–83%.
- **WildFake strict LORSO (corrected 2026-11-05):** five-seed held-out
  real-source AUROC is 0.579 (LAION-5B) to 0.942 (Church); ImageNet is 0.758.
  The earlier 0.967–0.986 result is retracted because the held-out real source
  leaked into fitting. See `CORRECTIONS_2026-11-05.md`.

## Running jobs

- `exile86/uncharted-wildfake-patch-features`: complete; 30,000 rows,
  corrected adjacency cache downloaded.
- `exile86/uncharted-wildfake-patch-adjacency`: complete; corrected
  horizontal/vertical grid adjacency, merged into the full cache.
- `exile86/uncharted-wildfake-dino-canon-mean-cpu`: complete; canonical
  mean cache and native/canonical comparison downloaded.
- `exile86/uncharted-wildfake-dino-low-token-cpu`: complete; full 30k
  low8/low16/low32 cache and verdict downloaded.
- `exile86/uncharted-wildfake-diffusion-residual`: public SD1.4 UNet prior residual
  on a ~1.3k-image WildFake subset; queued after the completed spectral job.

## Open questions

1. Can any content-matched low-level or local-texture feature separate FFHQ
   from StyleGAN after JPEG96? (Local patch survives condition holdout, but
   full-source LOGO remains far below CLIP.)
2. Does a diffusion-prior residual separate real from generated images, or is
   it only a same-family/SD detector? (Diffusion pilot.)
3. Can a GAN-specific detector transfer across StyleGAN/StarGAN/DF-GAN, or
   does each generator require its own coverage? The full 26-generator probe
   says no universal direction; the remaining route is source-balanced
   coverage or a new process measurement.
4. How should thresholds be calibrated for real social-media distributions
   where the nominal 1% FPR becomes 4.5%?
5. Can selective prediction plus human review be a defensible deployment
   design even when the worst generator is near chance?

## Next actions

- Pull the canonical 30k DINO mean cache and compare it with native input.
- The low-token replay is complete and demoted to an auxiliary GAN-side
  diagnostic; do not promote its local StyleGAN3 pilot.
- Run a source-balanced / label-shuffle control for the new mean+CLIP fusion,
  not just all-real pooling.
- Compare against a PatchHead-style DINO spatial head; patch tokens alone are
  not a novel claim (arXiv:2608.09223).
- Pull the diffusion residual output and train a LOGO probe on its features.
- If diffusion residual works only on SD-family generators, report it as a
  prior-family detector, not a general mechanism.
- Keep `LOGBOOK.md` append-only; update this file only at phase boundaries.

## Constraints

- Do not use the old GenImage shard split for a generalization claim.
- Always separate seen-family versions from genuinely new families.
- Always set thresholds on validation reals, never on test reals.
- Report GAN, diffusion and other macro means; never hide StyleGAN behind a
  pooled number.
- A candidate feature block must pass a real-source classification control.
- The parent detector uses 128×128 Lanczos + JPEG q90; low-level probes use a
  shared canonical input and must report native-vs-canonical differences.
