# Synthesis — What Died, and What the Deaths Have in Common

## One-paragraph result

Across forty-four probes, the low-level process stories still failed after
canonicalization: physical, projective, response, depth, phase, color,
semantic-patch, operator-residual, spectral and one-class probes all landed
between roughly 0.38 and 0.67 on the hard unseen-generator tests. The
multi-generator data story survived a much stronger test than before: on a
clean eight-generator Kaggle package it raises held-out SD1.4 from 0.637 to
0.966, and the gain survives PNG/JPEG container changes. On WildFake’s 26
generators, however, leave-one-generator-out is 0.935 overall but only 0.842
for GANs, with StyleGAN at 0.532 and StarGAN at 0.685. The most important
result is now a **two-sided boundary**: generator diversity is a real data
mechanism for diffusion models, but it does not cover high-quality GAN faces,
and it does not transfer cleanly to real-world Reddit images.

The full 30,000-row WildFake replay makes the second boundary sharper. The
corrected 29-stat patch probe reaches only **.841 macro / .777 GAN / .650
StyleGAN / .538 StarGAN** under leave-one-generator-out; CLIP is **.935 /
.838 / .535 / .669**. The local three-GAN patch lead was a selected subset,
not a full-set law. A DINO mean-token probe plus CLIP gives .951 all-real and
.926 nearest-source fusion, but a real-only source control reaches .734 and
the same-source matched detector is .941; this is a source-confounded positive,
not a clean process mechanism. The corrected local adjacency implementation
raises the three-GAN StyleGAN linear result from .762 to .797, while the full
result remains weak.

The external transfer is equally important. A WildFake-trained probe gives
OpenFakeTiny patch/DINO-mean/CLIP/CLIP+mean of **.691/.774/.823/.846** and
Reddit CLIP **.599**. On GenImage ADM/GLIDE, CLIP is **.885/.872**, DINO mean
**.633/.661**, patch **.659/.432**, and fusion .794/.802. CLIP transfers
across datasets; the local mean/patch story does not.

A stricter unseen-generator test that also removes the current transform
condition gives mean/CLIP/fusion macro **.907/.938/.946** (GAN
**.851/.875/.892**), with StyleGAN .801/.717/.793 and StarGAN
.556/.731/.668. The real-only source control is still .766, so this is a
strong content-matched cross-generator cue but not a clean, universally
source-independent detector.

The independent StyleGAN3 package (10k real + 10k fake faces) is a direct
domain-transfer check: WildFake-trained CLIP/mean/fusion reaches only
**.669/.686/.708**, although random-split training inside the same package
reaches **.993/.973/.993**. In-domain separability is therefore not evidence
of a transferable generator fingerprint.

A separate low-norm-token pilot is more promising: averaging the 32 lowest-norm
DINO tokens per image gives local 11-group LOGO .880 and external StyleGAN3
transfer .849, versus .759 for mean-token and .761 for CLIP; source controls
are .59/.38. This is a lead for full 30k replication, not yet an accepted
universal mechanism.

The full 30k replay did not confirm that lead: low32 all-real/matched is
**.911/.846**, below uniform mean **.930/.880** and CLIP **.935/.904**.
Low32 StyleGAN/StarGAN is **.707/.581** versus mean **.730/.597**. The local
pilot is therefore retained only as an auxiliary GAN-side diagnostic.

The full native-vs-canonical mean check also passes a container control:
native mean is .930/.880 (all-real/matched), canonical 128×128 JPEG90 mean
is .913/.838; fusion drops from .951/.926 to .943/.908. The mean signal loses
some strength in the shared container but does not disappear. In canonical
space, matched fusion is .908 while the real-only source control is .745.

## Results table

Numbers are mean AUROC over three data shards, five seeds where applicable.
`seen` is BigGAN; `ADM` and `GLIDE` are unseen during fitting.

| mechanism | controlled input | seen | ADM | GLIDE | verdict |
|---|---:|---:|---:|---:|---|
| PCP physical probes | canonical | 0.936 | 0.499 | 0.870 | native-resolution artefact / GLIDE diagnostic |
| projective geometry | canonical | 0.816 | 0.418 | 0.567 | line-count and shard effects dominate |
| transformation response | canonical | 1.000 | 0.652 | 0.994 | static descriptor is enough; native ADM gain is a confound |
| depth–texture | canonical | 0.925 | 0.515 | 0.738 | ADM fails; GLIDE explained by texture control |
| phase congruency | canonical | 0.873 | 0.626 | 0.753 | weaker than spectral baseline |
| chromatic factorization | canonical | 0.870 | 0.517 | 0.494 | weaker than static color |
| semantic patch hierarchy | canonical | 0.963 | 0.615 | 0.706 | weak relational residual; no CLIP gain |
| response operator | canonical | 0.999 | 0.529 | 0.968 | no ADM transfer; response dominates |
| content-conditioned residual | canonical | — | 0.705 | 0.993 | no stable gain over CLIP; weak shard effect |
| mixture of process laws | canonical | — | 0.56–0.63 | 0.95–0.96 | clustering did not beat global operator |
| depth-instrument disagreement | canonical | — | 0.736 | 0.607 | pilot below single-instrument depth |
| causal occlusion | canonical | — | 0.580 | 0.850 | pilot failed unseen-generator threshold |
| counterfactual view MLP | canonical | — | 0.772 | 0.955 | ADM gain matched by response-shuffled control; GLIDE below response-only |
| end-to-end ResNet18 | 128 pixels | 0.996 | 0.648 | 0.846 | 800/shard; 300/shard ADM 0.735 did not replicate |
| image-level counterfactual pairs | 128 pixels | — | 0.697 | 0.815 | clean baseline 0.726/0.863; consistency/TTA did not help |
| multi-generator supervised | CLIP+DINO | — | clean Kaggle SD1.4 .637→.966; WildFake diffusion macro .963 | WildFake GAN macro .842; StyleGAN .532 | **conditional positive; not universal** |
| leave-one-generator-out | CLIP+DINO | — | MJ 0.680→0.898 / 0.594→0.990; Wukong 0.705→0.942 / 0.637→0.998 | — | same-shard cross-family diversity is real; shard shift remains |
| test-time alignment | CLIP+DINO | — | 0.697 raw / 0.553 CORAL | 0.760 raw / 0.564 CORAL | global mean/covariance alignment fails |
| target-label calibration | CLIP+DINO | — | 0.653 raw / 0.639 isotonic; ECE 0.324→0.075 | 0.717 raw / 0.705 isotonic; ECE 0.268→0.061 | useful confidence correction, not a ranking fix |
| shard identifiability audit | real-only features | — | shard AUROC 0.998–1.000 | same | shard is a near-perfect nuisance variable |
| shard-adversarial encoder | CLIP+DINO MLP | — | 0.563 (both) | 0.625 → 0.583 | simple adversarial removal does not work |
| pooled/random re-shard | CLIP+DINO | — | ADM 0.877 ±0.008 | GLIDE 0.866 ±0.005 | signal exists when batch partition is removed |
| Kaggle 8-generator set | 128 pixels, PNG/JPG96 | — | same-container SD1.4 ~.96; cross-container .94–.95 | GLIDE .97–.98 | container-robust independent diversity gain |
| OpenFakeTiny full | 128 pixels | — | pooled .9585 ±.0048; seen-family .965; new-family .904 | Reddit .824; 4.5% real FPR at 1% core threshold, 44% fake recall | positive but family/domain-limited |
| OpenFake one-class | CLIP+DINO, real only | — | Mahalanobis .403; kNN .428; IsolationForest .446 | new-family .381/.372/.386 | falsified; modern fakes sit near the real manifold |
| Spectral / noise residual | 28 residual/spectrum features | — | OpenFake .650/.669; WildFake LOGO .749 | WildFake fusion .9363 vs CLIP .9346; StyleGAN .536 vs .532 | weak; rejected as a GAN fix |
| WildFake 26-generator LOGO | CLIP+DINO | — | macro .9346 ±.0992 | GAN .842 ±.171 vs diffusion .963 ±.025; StyleGAN .532 [.478,.582], StarGAN .685 [.638,.726] | decisive failure boundary |
| WildFake strict LORSO | CLIP+DINO + val threshold | — | corrected five-seed AUROC .579–.942 | ImageNet .758; LAION-5B .579 | old .967–.986 retracted after real-source leakage fix |
| Reddit target calibration | isotonic / temperature on labeled Reddit | — | isotonic ECE .254→.051; AUROC .812→.799 | FPR 4.2%→7.5%; temperature ECE .272 | fixes confidence, not ranking/tail FPR |
| CLIP/DINO disagreement | two probes, abstention | — | error-detection AUROC .78–.81 | 50% coverage: TPR@1% FPR .72–.79 vs .44–.55 full; retained GAN errors still 53–83% | useful triage, not a GAN fix |
| Representation ablation | CLIP-only / DINO-only / concat | — | macro .9244 / .8606 / .9346 | GAN .8118 / .7766 / .8421; StyleGAN .470 / — / .532 | neither encoder solves GAN faces |
| Cross-GAN transfer | content-matched one-GAN probe | — | diagonal .969–1.000 | StyleGAN→GigaGAN .362, StarGAN→GigaGAN .262, BigGAN→StyleGAN .422 | no universal GAN direction |
| Few-shot coverage | k labeled fakes + k matched reals | — | DF-GAN k=2 .962; StarGAN k=20 .941 | StyleGAN k=100 .723, k=400 .819 (base .532) | most GANs cheap to cover; StyleGAN is not |
| Local DINO patch tokens | 29 token-covariance/neighbourhood stats | — | 3-GAN subset: StyleGAN .762 / RF .776 vs CLIP .623; StarGAN .865 vs .647. Full 30k LOGO: patch .841 / GAN .777 / StyleGAN .650 / StarGAN .538 | CLIP full LOGO .935 / GAN .838; corrected adjacency; OpenFake/GenImage do not rescue patch | local lead only; not a full-set law |
| Content-gated patch/CLIP mixture | zero-shot CLIP face/animal/object gate | — | leak-free 6-generator, 5 seeds: patch .856, CLIP .784, gate .881 | StyleGAN .785, StarGAN .776, DF-GAN .964, BigGAN .908, VQGAN .911, VQVAE .943 | modest mixture-of-experts pilot; needs 26-generator validation |
| OpenFake patch cross-check | 29 DINO patch stats | — | patch .732; DINO mean .877; CLIP .925; patch+CLIP .925 | new-family patch .648 vs CLIP .844 | no modern-diffusion gain; confirms GAN-face specificity |
| StyleGAN-seeded patch transfer | train StyleGAN/FFHQ, test StarGAN/disjoint FFHQ | — | subset patch .867, patch+mean **.940** vs CLIP .638 | full native-source cross StyleGAN/FFHQ→StarGAN/CelebA-HQ patch/mean/CLIP **.868/.901/.758**; reverse **.779/.694/.587**; DF-GAN .950/.993 but animal-content confounded | positive asymmetric shared-face cue |
| StyleGAN-seeded patch on OpenFake | train StyleGAN/FFHQ, test OpenFake | — | patch .511, mean .544, patch+mean .468 | no modern-diffusion transfer | confirms GAN-face specificity |
| Canonical 128/JPEG90 patch | same statistics on shared container | — | StyleGAN .730/.766; StarGAN .820 | mixed-six gate .854 vs CLIP .784 | survives container, loses .03–.05 |
| GenImage patch probe | 3 shards, real+BigGAN -> ADM/GLIDE | — | same-shard ADM .464–.663, GLIDE .576–.799 | pooled .623/.641 vs CLIP .829/.905 | rejected; no diffusion transfer |
| DINOv2-base capacity | 86M backbone, same 29 stats | — | StyleGAN .837, mixed patch .913; canonical .810/.896 | OpenFake .813 vs CLIP .925; GenImage pooled .697/.670, fusion .841/.908 | capacity helps GAN faces, not diffusion |
| Full WildFake 30k replay | corrected 29 patch + DINO mean/CLIP, 5 seeds | — | patch macro .841 / GAN .777; CLIP .935 / .838; mean+CLIP .951 / .871 | matched fusion .926; source control .734; OpenFake CLIP .823, concat .846; Reddit .599; GenImage CLIP ADM/GLIDE .885/.872 | source-confounded positive; no universal mechanism |
| Independent StyleGAN3 faces | 10k real + 10k fake | — | in-package CLIP/mean/fusion .993/.973/.993 | WildFake-trained **.669/.686/.708** | near-perfect in-domain does not transfer |

The earlier CLIP+DINO reference on the full three-shard cache is roughly
**0.835 ADM / 0.832 GLIDE** (see the parent project's results), so none of the
new mechanisms closes the gap.

### What changed this round

The earlier sentence “multi-generator diversity is rejected as general” was
too strong. It came from shard 1→2 transfer, where real-only features identify
the shard at AUROC 0.998–1.000. On a clean external package, adding other
generators raises held-out SD1.4/SD1.5/Wukong/MidJourney/GLIDE from
0.48–0.87 to 0.91–0.98, and a matched-volume control (1,680 fakes) still moves
SD1.4 from 0.742 (BigGAN-only) to 0.914 (one other generator) to 0.964 (seven
others). Diversity is a real data mechanism when the batch protocol is clean.
The five-seed paired gains for SD1.4/SD1.5/Wukong/MidJourney are +0.31 to
+0.43 with 95% CIs excluding zero; GLIDE gains +0.11 and VQDM +0.05. ADM is
the exception: −0.014 [−0.020, −0.007], so adding other generators does not
help this target. The BigGAN row is an in-domain upper bound, not a held-out
comparison, because its “BigGAN-only” arm trains on the test generator.

WildFake shows what it does not cover. Across 26 held-out generators the macro
AUROC is 0.935, but the six GANs average 0.842 and StyleGAN reaches only 0.532.
The diffusion subset averages 0.963. This is not a threshold problem: at a
validation-fixed 1% FPR, StyleGAN recall is 1.8%.

The neighbor audit explains why. A real-source classifier on CLIP+DINO
reaches 0.932 accuracy, and StyleGAN’s nearest real source is FFHQ, StarGAN’s
is CelebA-HQ, and DF-GAN’s is AFHQ. The GAN faces sit on the exact real source
used to train them. There is no source/content gap left for the detector to
exploit; only a genuine formation-process cue could help.

A content-matched cross-GAN transfer matrix confirms that CLIP+DINO has no
universal GAN direction. In-domain AUROC is 0.969–1.000, but StyleGAN→GigaGAN
is 0.362, StarGAN→GigaGAN 0.262 and BigGAN→StyleGAN 0.422. Only the ImageNet
GANs (BigGAN/GALIP/GigaGAN) transfer among themselves at 0.80–0.96, which is
consistent with shared content/style rather than a shared process cue.

The 30k WildFake spectral screen confirms the same boundary. Standalone
leave-one-generator-out is 0.749; fusing it with CLIP+DINO moves 0.9346 to
0.9363, and StyleGAN only moves from 0.532 to 0.536. Spectral residual
statistics are not the missing GAN mechanism.

The few-shot label-cost curve adds a practical distinction. DF-GAN reaches
0.962 with two labeled fakes, StarGAN reaches 0.941 with twenty, and the
ImageNet GANs are close to their base performance by k=2–10. StyleGAN is the
exception: 0.723 at k=100, 0.800 at k=200, and 0.819 at k=400. “Collect a few
examples” is a viable coverage strategy for most GANs, but not for StyleGAN.

The local DINO patch-token screen is a moderate positive lead, but the first
version of this experiment leaked real images between train and test. After a
strict group×condition split with five seeds, StyleGAN is **0.762
[0.707,0.817] (linear)/0.776 (RF)** for patch-only versus **0.623** for
CLIP+DINO; StarGAN is **0.865 [0.795,0.936] (linear)** versus 0.647. Late
fusion is not better than patch
alone. RF real-vs-real source controls on StyleGAN are .46–.60, and
the same fake rows paired with a different real source give .797–.935, so
the cue is not tied to FFHQ identity (this is source robustness, not new-fake
generalization). A low-level brightness/contrast/saturation/Laplacian
control reaches only .441, versus .743 for patch. A single training-free
`-token_norm_mean` statistic already reaches .707; the full 29-feature probe
is .762. DF-GAN remains
content-confounded. The earlier
0.777/0.885/0.910 numbers and the single-split RF 0.941 are retracted as
leakage-inflated.

A six-generator mixed test (adding BigGAN/VQGAN/VQVAE and ImageNet) with the
same leak-free split gives patch macro **.856**, CLIP **.784**, and a
zero-shot CLIP semantic gate **.881** (gated linear). The supervised gate
fails on DF-GAN, so the semantic router is essential. Per generator with the
gate: StyleGAN .785, StarGAN .776, DF-GAN .964, BigGAN .908, VQGAN .911,
VQVAE .943. This is a practical mixture-of-experts pilot, not a solved
mechanism; it has only six generators and needs 26-generator replication.

The OpenFake cross-check rules out a general story: patch pooled is .732,
DINO mean .877, CLIP .925, and patch+CLIP remains .925; on genuinely new
families patch is .648 versus CLIP .844; a single training-free
`-token_norm_mean` is only .503. The patch cue is GAN-face specific, not a
universal AI-image detector.

The independent GenImage probe fails on diffusion as well: same-shard ADM is
.464–.663, GLIDE .576–.799; pooled random re-shard gives .623/.641, versus
CLIP .829/.905. The DINO mean token also gives only .695/.806 pooled; the
failure is in the representation, not just the statistic choice. CLIP 7×7
patch statistics are even lower (.515/.599 pooled), and adding them to CLIP
does not improve the result.

The leak-free cross-GAN matrix provides the strongest transfer result:
training on StyleGAN/FFHQ and testing on StarGAN/FFHQ gives patch .867 and
patch+mean **.940**, versus CLIP .638; the reverse is .757/.696 versus .585.
Both are human faces with the same real source, so this is not source overlap.
With StarGAN’s native CelebA-HQ reals instead of FFHQ, the forward transfer
still gives patch .788 / patch+mean .897; it weakens but survives the
real-source change.
The same StyleGAN/FFHQ-trained probe scores only .475 (patch), .514
(patch+mean) and .520 (CLIP) on FFHQ-vs-CelebA-HQ **real** faces, so it is
not a human-source classifier.
DF-GAN reaches .950/.993, but a real-real FFHQ-vs-AFHQ classifier tested on
the same DF/AFHQ split gives .041 (opposite direction): DF fakes sit on the
human side of the content axis. DF-GAN is therefore excluded from the clean
evidence.

Scaling the frozen backbone from DINOv2-small to base raises the WildFake
StyleGAN result from .762/.776 to **.837/.823** and mixed-six patch from .856
to .913; canonical numbers remain .810/.896. Source controls stay .40–.49,
but cross-GAN StyleGAN→StarGAN drops to .696, and OpenFake/GenImage remain
far below CLIP. Capacity is a real lever for the face-GAN cue, not a general
fix. Under canonicalization, the base cross-GAN numbers are .688 (fixed
FFHQ) / .738 (native CelebA-HQ), with real-real source controls .417–.462;
the base cue is more StyleGAN-specific, not a shared GAN direction.

A StyleGAN-seeded patch detector tested directly on OpenFake’s modern
diffusion test set is at chance: patch .511, mean .544, patch+mean .468.
The cue is GAN-face specific, not a universal generated-image detector.

Canonicalizing patch inputs to 128×128 JPEG90 keeps the signal: StyleGAN
.730 linear / .766 RF, StarGAN .820, and mixed-six semantic gate .854 versus
CLIP .784. The effect is not just native resolution, though it loses about
.03–.05 AUROC relative to the native pipeline.

Cross-GAN transfer also survives canonicalization: StyleGAN/FFHQ→StarGAN/
FFHQ is .823 (native .867), the native CelebA-HQ version is .762 (native
.788), and the reverse is .718/.707. The shared face cue is not a container
artifact.

Object-generator transfer looks strong (BigGAN→VQGAN .978, canonical .923) but
the same BigGAN/ImageNet probe separates ImageNet from church/CelebA-HQ/AFHQ
**real** images at .809/.995/.981. The object-domain result is therefore
content/source-confounded and is excluded from the clean GAN evidence.

OpenFake’s 0.959 is also not a cross-family claim. Of 609 test fakes, 543 are
new versions of families seen in training (0.965) and only 66 are genuinely
new families (0.904). The Reddit split is the real out-of-domain stress test:
0.824 AUROC, 4.5% real FPR at a threshold set for 1% FPR on core reals, and
44% fake recall.

Target-domain calibration does not solve this. Isotonic regression cuts
Reddit ECE from .254 to .051 but AUROC falls from .812 to .799 and the
1%-nominal threshold now yields 7.5% real FPR; temperature scaling leaves ECE
at .272. Confidence can be repaired; ranking and tail false positives cannot.

### Combination check

Concatenating CLIP+DINO with all low-level process features gave ADM
**0.787** (CLIP-only 0.757, low-level-only 0.669) and GLIDE **0.977**
(CLIP-only 0.850, low-level-only 0.988) on the 300/shard screen. The ADM
combination reduced shard range from 0.161 to 0.039, but it gained mainly by
rescuing one weak shard and did not beat CLIP on the other two. This is a
weak complementarity signal, not a general win.

### Related work and novelty check

The DINO patch-token direction is not novel by itself. **PatchHead**
(arXiv:2608.09223, 2026) freezes DINO and learns a 2-D spatial aggregation
head with LoRA; it reports 94.6% average balanced accuracy across nine
cross-dataset benchmarks and improves the worst case from 82.4% to 89.4%.
**DINO-Detect** (arXiv:2511.12511, 2025) uses a DINOv3 teacher-student
distillation for motion-blur robustness. Training-free RIGID-style work
(arXiv:2411.19117) uses DINOv2 perturbation sensitivity. Our 29 hand-built
statistics are therefore a **diagnostic probe**, not a new SOTA method.
Targeted arXiv queries for “token norm” plus generated-image detection
returned no direct paper; PatchHead is the closest work. The norm/anisotropy
cue is therefore a potentially novel diagnostic, but not yet a defensible
method claim without the 26-generator comparison.

A small PatchHead-style attention head trained on only 840 samples overfits:
validation AUROC reaches 1.0 while held-out StyleGAN is .646 and StarGAN .803,
both below the hand-built 29-feature probe (.762/.865). PatchHead’s advantage
requires its large-scale training/LoRA regime; “learnable patch head” alone
is not a free improvement.

The defensible contribution is narrower: a content- and source-controlled
map of the GAN blind spot, the finding that token-norm/anisotropy statistics
carry a real StyleGAN cue (0.762–0.776 versus CLIP 0.623 after leak-free
splits), and the observation that a zero-shot semantic router can combine
patch and CLIP experts (0.881 macro on six generators). Any paper claim must
compare against PatchHead on the same 26-generator/GAN-balanced protocol.

The low-level probes use a shared 256x256/JPEG-Q90 working input; the parent
CLIP detector uses 128x128. This is a deliberate preservation of more
local structure, but it is a resolution caveat, not a hidden matched control.

## Three recurring failure modes

### 1. The process probe measures the pipeline

The native ADM response profile reached 0.859. A shared 256x256/JPEG-q90
pipeline reduced it to 0.652. This is not a small nuisance: the probe was
measuring how the benchmark stored and resampled images, then calling that
“operator response”.

### 2. The process probe measures content

Projective geometry, depth, phase, and color features are strongly related to
line density, texture energy, saturation, and scene class. When those
statistics are matched or residualized, the apparent geometry signal usually
vanishes or reverses. The semantic-patch probe makes this explicit: patch
relations are more useful than patch std, but still mostly a semantic/content
residual.

### 3. Seen-generator learning is not a mechanism test

Several probes reach 0.95–1.0 on BigGAN. That number is nearly meaningless for
the question: a supervised head can always find the BigGAN side of the
boundary. The meaningful number is the unseen-generator result after the
native-pipeline and content controls.

## The subtle connection

The law-based, manifold-based, and operator-based probes look different, but
most reduce to one of two operations:

- estimate a marginal statistic of the image field, or
- estimate a pairwise response under a transformation.

Neither operation forces the image to be explained by a **single causal scene
and a single formation history**. That is why they can all show strong
seen-generator numbers while failing on ADM: the common missing variable is
not “more features”, but an intervention that separates process from content
and from the benchmark container.

## Controls and a content-matching pilot

- Real-vs-real controls on the response and semantic-patch features were
  approximately 0.49–0.50 AUROC.
- Label-shuffle controls were approximately 0.49–0.50.
- PGC was checked with line-count matching and line shuffling; depth with a
  horizontal-flip consistency control; response with static and native-vs-
  canonical controls; phase and color with static spectral/color controls;
  operator algebra with condition shuffle and random-operator controls.
- A nearest-neighbor content-matching pilot on the response profile improved
  ADM from about 0.65 to about 0.70, still far below the CLIP reference and not
  enough to justify a new mechanism.
- At the larger 800/shard response sample, the content-matched residual was
  ADM **0.705** versus raw process **0.611** and CLIP **0.727**; adding it to
  CLIP gave **0.741**, but the gain again came mainly from one weak shard.
  On GLIDE the residual **0.993** was no better than raw process **0.992** and
  was worse than process when concatenated with CLIP.
- A real-only **mixture of process laws** (K=1/4/8/16) did not beat the global
  operator or response baseline; ADM stayed at 0.56–0.63 and GLIDE at about
  0.95–0.96.
- A first **two-depth-instrument disagreement** pilot was also negative: ADM
  disagreement 0.736 versus single-instrument 0.831; GLIDE 0.607.
- A 4x4 **causal occlusion attribution** pilot reached ADM 0.580 / GLIDE
  0.850; occlusion structure did not add a stable ADM signal.

## What would be worth doing next

1. **GAN-specific, content-matched mechanism:** compare FFHQ real faces with
   StyleGAN fakes at the same resolution and container, then test spectral
   residual, local texture and frequency fingerprints. The WildFake spectral
   kernel is already extracting the full 30,000-image feature table for this.
2. **Diffusion inversion / score residual:** a real-trained diffusion prior
   could test whether an image's denoising trajectory is compatible with the
   prior. This is a genuinely different measurement device, not another
   classifier on the same features.
3. **Real-world OOD calibration:** Reddit and social-media recompression show
   a 4.5% real FPR at a nominal 1% threshold. Any deployment claim needs a
   target-domain calibration set, not just benchmark reals.
4. **Balanced benchmark construction:** GAN, diffusion, autoregressive and
   video generators should be balanced by sample count, with source-matched
   reals and a fixed container protocol. Otherwise pooled numbers are dominated
   by whichever family is easiest or most numerous.

## Epistemic conclusion

The exploration did leave a mark: it converted a collection of attractive
“physics/geometry/operator” stories into a reproducible map of what survives
control. The strongest current statement is:

> Multi-generator data substantially improves unseen-diffusion detection and
> survives PNG/JPEG container changes, but it does not solve high-quality GAN
> faces or real-world distribution shift. Low-level process, one-class and
> spectral probes do not survive source/content controls. Local DINO patch
> statistics are a three-GAN lead, not a full-set law: on all 26 WildFake
> generators the corrected patch probe reaches .650 StyleGAN / .538 StarGAN,
> while CLIP reaches .535 / .669. A mean-token + CLIP probe reaches .926 with
> nearest-source testing, but its source-only control is .734 and the gain
> does not transfer to GenImage/OpenFake.

That is a sharper and more useful result than a new weak detector. The
remaining problem is **coverage and measurement**, not another classifier head.
