# Mechanism Registry

This is the broad-screen ledger. A mechanism is not accepted because it has a
good seen-generator score; it must survive canonicalization, line/statistic
controls, and unseen-generator replication.

| ID | Mechanism | Main observable | Status | Why |
|---|---|---|---|---|
| 1 | Physical consistency probes | shot noise, CFA, JPEG grid, noise-content independence | falsified as general; GLIDE diagnostic | ADM native signal disappeared after shared preprocessing; GLIDE cue redundant with CLIP |
| 2 | Projective geometry | line-field vanishing-point consistency | falsified | ADM 0.511, GLIDE 0.564; line density/shard effects dominate |
| 2a | Real-manifold baseline | Gaussian/PCA/kNN on CLIP+DINO | demoted control | standard one-class detection on the old representation; not a new mechanism |
| 3 | Transformation response | response curves under JPEG/resize/blur/noise | falsified as stated | native ADM 0.859 collapsed to 0.652; static descriptor 0.671; GLIDE static already 0.986 |
| 4 | Depth-texture factorization | depth smoothness, edge coupling, shading, flip consistency | falsified | ADM 0.515; GLIDE 0.738 but texture control 0.740 |
| 5 | Scale-consistent phase | Gabor phase congruency across scales | falsified as general | phase ADM 0.626, GLIDE 0.753; spectral baseline stronger and response does not add |
| 6 | Chromatic/shading factorization | common-mode vs chromatic log gradients | falsified | ADM 0.517, GLIDE 0.494; static color better |
| 7 | Semantic patch hierarchy | patch covariance, local/long-range token relations | weak, not accepted | ADM 0.615, GLIDE 0.706; CLIP combination did not improve |
| 8 | Response operator algebra | real-only operators mapping clean to transformed descriptors | falsified as general | ADM 0.529, GLIDE 0.968; response profile stronger on ADM and GLIDE |
| — | CLIP + low-level combination | concatenation, same rows | weak complementarity only | ADM 0.787 vs CLIP 0.757 on 300/shard screen; unstable, loses on 2/3 shards |
| 9 | Content-conditioned process residual | CLIP-neighbour residual of process features | weak diagnosis, not accepted | 800/shard ADM residual 0.705 vs CLIP 0.727; random-neighbour control falls to 0.613 |
| 10 | Multi-instrument depth disagreement | V1/V2 depth-map disagreement | pilot failed | ADM disagreement 0.736 vs single-instrument 0.831; GLIDE 0.607 |
| 11 | Mixture of real process laws | cluster-specific real transformation operators | falsified | best ADM 0.632 at K=1; K=4–16 did not beat global/response |
| 12 | Causal occlusion attribution | DINO CLS changes under 4x4 occlusion | pilot failed | ADM 0.580; GLIDE 0.850, not a stable unseen-generator signal |
| 13 | Counterfactual view learning | MLP on clean/counterfactual response views | rejected | ADM CCN 0.772 vs shuffled-CCN 0.775; gain is regularization, not process |
| 14 | End-to-end pixel ResNet18 | canonical pixels, layer4/head fine-tune | baseline, not superior | seen 0.996, ADM 0.648, GLIDE 0.846 at 800/shard; 300/shard ADM was 0.735 |
| 15 | Image-level counterfactual pairs | clean/transformed ResNet views + consistency | falsified | clean CNN ADM 0.726; consistency 0.697; TTA hurt |
| 16 | Multi-generator supervised training | clean 8-generator Kaggle set; 26-generator WildFake | **conditional positive, not universal** | Kaggle SD1.4 .637→.966; cross-container .94–.95; WildFake diffusion macro .963 but GAN macro .842. The old shard1→2 failure was a batch-protocol confound. |
| 17 | Leave-one-generator-out | held-out VQDM/MidJourney/Wukong; 26 WildFake generators | positive for diffusion; GAN boundary | MJ .680→.898 / .594→.990; Wukong .705→.942 / .637→.998; WildFake macro .935, StyleGAN .532, StarGAN .685 |
| 18 | Test-time feature alignment | target mean/zscore/CORAL without labels | falsified | raw 0.697/0.760; CORAL 0.553/0.564 |
| 19 | Target-label calibration | 30% target labels; isotonic/FPR threshold | useful engineering, not ranking | ADM ECE 0.324→0.075; GLIDE 0.268→0.061; AUROC slightly lower |
| 20 | Shard identifiability audit | real-only feature classifier for shard | confirms dominant confound | pairwise shard AUROC 0.998–1.000; balACC 0.974–0.999 |
| 21 | Shard-adversarial encoder | gradient-reversal shard head on source MLP | falsified | ADM 0.563 both; GLIDE 0.625 → 0.583 |
| 22 | Kaggle multi-generator external test | 8-generator conference set, PNG/JPG96 | **positive external, container-robust** | same-container SD1.4 ~.96; cross-container .94–.95; matched-volume control passes. Not a universal law: see #26. |
| 23 | OpenFakeTiny external test | 2,500 train / 1,250 disjoint-name modern-model test | **positive but family-confounded** | pooled 0.9585 ±0.0048; seen-family 0.965 (543 fakes); new-family 0.904 (66 fakes); Reddit OOD 0.824 |
| 24 | Real-manifold one-class detection | Mahalanobis / kNN / IsolationForest on real-only training | **falsified** | pooled 0.403 / 0.428 / 0.446; new-family 0.381 / 0.372 / 0.386; supervised 0.963. Modern fakes sit near the LAION/Pexels manifold. |
| 25 | Spectral / noise-residual detector | 28 PNG+JPEG90 features (residual moments, radial slope, autocorrelation, peaks, chroma, JPEG grid) | **weak; not a GAN fix** | OpenFake 0.650/0.669, fusion +0.0006, real-source 0.804; WildFake LOGO 0.749, fusion 0.9363 vs CLIP 0.9346, StyleGAN 0.536 vs 0.532, StarGAN 0.718 vs 0.685 |
| 26 | WildFake 26-generator LOGO | 26 independent held-out generators, 112 test fakes each | **decisive boundary result** | macro 0.9346 ±0.0992; GAN 0.8421 ±0.1712 vs diffusion 0.9634 ±0.0254; StyleGAN 0.5315, StarGAN 0.6853 |
| 27 | Leave-one-real-source threshold transfer | 6 real sources held out; threshold fixed on remaining validation reals | **mixed; old result retracted** | Corrected strict five-seed AUROC is 0.579–0.942; ImageNet 0.758. The old 0.967–0.986 run leaked the held-out source into fitting. |
| 28 | OpenFake Reddit stress test | 1,250 Reddit images (1,020 fake / 230 real) | **negative OOD result** | AUROC 0.824; core-real 1% threshold → Reddit real FPR 4.52%, fake TPR 44.1%; at 5% → 17.6% FPR, 68.5% TPR |
| 29 | CLIP/DINO disagreement triage | independent CLIP and DINO probes; abstain on high disagreement | **positive for selective prediction, not ranking** | error-detection AUROC 0.78–0.81; generator AUROC vs mean disagreement Spearman −0.86 to −0.91; at 50% coverage TPR@1% FPR 0.72–0.79 vs 0.44–0.55 full; retained StyleGAN errors 77–83% |
| 30 | Content-matched cross-GAN transfer | one GAN + its real source -> another GAN | **no universal GAN artifact** | diagonal .969–1.000; StyleGAN→GigaGAN .362, StarGAN→GigaGAN .262, BigGAN→StyleGAN .422; only ImageNet GANs transfer among themselves (.80–.96) |
| 31 | Few-shot generator coverage | k labeled fakes + k matched reals; specialized probe averaged with base | **practical, strongly generator-dependent** | DF-GAN k=2 .962; StarGAN k=10 .854, k=20 .941; StyleGAN k=100 .723, k=200 .800, k=400 .819 (base .532) |
| 32 | Local DINO patch-token statistics | 29 token covariance/neighbourhood features, linear/RF probe | **local lead; fails at full WildFake scale** | Leak-free group×condition split, 5 seeds on the 3-GAN subset: StyleGAN patch-linear **.762** / RF **.776** vs CLIP **.623**; StarGAN **.865** vs .647. Corrected adjacency gives StyleGAN .797; full 30k LOGO is only .841 macro / GAN .777 / StyleGAN .650 / StarGAN .538 (CLIP .935 / .838). Canonical subset and OpenFake/GenImage do not rescue it. |
| 33 | Content-gated patch/CLIP mixture | zero-shot CLIP face/animal/object gate, routes to patch or CLIP | **six-generator pilot only; not extended** | Leak-free split, 5 seeds: patch .856, CLIP .784, zero-shot-gated linear **.881**, gated RF .874. Full 26-generator patch is too weak to make the gate a general solution. |
| 34 | DINO layer ablation | patch statistics from layers 3/6/9/12, leak-free split | **negative variation** | StyleGAN .531/.760/.740/.768; all layers .758. Last layer is best; earlier layers do not rescue StyleGAN. StarGAN all-layers .923; DF-GAN layer9 .987. |
| 35 | StyleGAN-seeded patch transfer | patch/patch+mean trained on StyleGAN vs FFHQ, tested on StarGAN vs disjoint FFHQ | **positive, asymmetric** | 3-GAN subset: StyleGAN→StarGAN patch .867, patch+mean **.940**, CLIP .638; reverse .757/.696, CLIP .585. Full 30k native-source cross: StyleGAN/FFHQ→StarGAN/CelebA-HQ patch/mean/CLIP **.868/.901/.758**; reverse **.779/.694/.587**; real-only source controls .43–.64. DF-GAN .950/.993 but animal-content confounded. |
| 36 | Patch + spectral fusion | concatenate 29 patch and 28 spectral features | **rejected** | StyleGAN .740 vs patch .762; StarGAN .870 vs .865; DF-GAN .877 vs .924. Spectral-only .616/.707/.627; no useful complementarity. |
| 37 | CLIP patch-token statistics | 7×7 CLIP ViT patch stats | **weaker than DINO for StyleGAN** | StyleGAN .678/.656 vs DINO .762/.776; StarGAN .853; DF-GAN .599/.657 (content); mixed gate .848. |
| 38 | GenImage patch probe | 3 shards, real+BigGAN -> ADM/GLIDE | **rejected** | DINO patch same-shard ADM .464–.663, GLIDE .576–.799; pooled .623/.641; DINO mean .695/.806; CLIP patch pooled .515/.599; patch+mean ADM .708/.886/.482, GLIDE .906/.926/.771. CLIP remains .829/.905. |
| 39 | DINOv2-base capacity | 86M backbone, same 29 stats | **capacity helps face GANs, not diffusion** | WildFake StyleGAN .837/.823 (small subset .762/.776), mixed patch .913, canonical .810/.896; canonical cross StyleGAN→StarGAN .688/.738, source controls .417–.462; OpenFake .813 vs CLIP .925; GenImage pooled .697/.670, fusion .841/.908. |
| 40 | Full WildFake 30k patch + mean-token fusion | corrected 29 stats; DINO mean; CLIP; 5 seeds | **source-confounded positive; not a universal detector** | patch LOGO .841 (GAN .777); CLIP .935 (GAN .838); DINO mean .930 (GAN .860); 50:50 fusion .951 (GAN .871). Matched-real fusion .926; same-source control .734. OpenFake transfer: patch .691 / mean .774 / CLIP .823 / concat .846; Reddit .599. GenImage ADM/GLIDE CLIP .885/.872, mean .633/.661, patch .659/.432. |
| 41 | Matched-source unseen-generator + held-out condition | other fakes + matched real only; remove test condition | **strong within-WildFake cue, source-confounded** | 3 seeds mean/CLIP/fusion macro .907/.938/.946; GAN .851/.875/.892; StyleGAN .801/.717/.793; StarGAN .556/.731/.668. Source-only CLIP .766. |
| 42 | Independent StyleGAN3 face transfer | 10k real + 10k fake faces, package metadata | **in-domain high, cross-package low** | WildFake-trained CLIP/mean/fusion .669/.686/.708; StyleGAN3 random-split .993/.973/.993. |
| 43 | Low-norm DINO token mean | average of 32 lowest-norm tokens, local subset + StyleGAN3 | **demoted: auxiliary GAN diagnostic only** | local pilot .880 and StyleGAN3 .849 did not replicate: full 30k all-real/matched low32 **.911/.846**, below mean **.930/.880** and CLIP **.935/.904**. ProGAN external .884 vs mean .936; GenImage ADM/GLIDE .433/.319. |
| 44 | Native vs canonical mean-token control | full 30k, 5 seeds | **container-robust, source still matters** | native/canonical mean .930/.913 all-real and .880/.838 matched; native/canonical fusion .951/.943 and .926/.908. Canonical matched fusion .908; real-only source control .745. |

## Recurring failure modes

1. **Native-pipeline confound:** a cue looks strong until all images share the
   same resize/JPEG pipeline. The ADM response-profile result is the clearest
   example.
2. **Content/density confound:** line density, texture energy, and color
   statistics vary by source; matching or residualizing them removes most of
   the apparent geometry signal.
3. **Seen-generator memorization:** depth and phase features classify BigGAN
   extremely well but do not transfer to ADM.
4. **Semantic residual:** after canonicalization, the surviving differences
   seem more semantic than physical. This is a hypothesis until tested by the
   semantic-patch and content-conditioned probes.
5. **GAN face blind spot:** high-quality StyleGAN/StarGAN faces are nearly
   indistinguishable from real faces for CLIP+DINO. Pooled or diffusion-heavy
   benchmarks hide this because GAN samples are a small fraction.
6. **Source shift masquerading as detection:** one-class scores and spectral
   descriptors mostly separate real-image sources, not real from fake. A
   source-balanced or content-matched control is mandatory.
7. **Same-family version inflation:** OpenFake’s “unseen model” test is mostly
   new versions of known families. Pooled 0.959 falls to 0.904 on 66 truly new
   family samples; report both.

The combination test also failed to improve the best single cue: adding the
low-level families to CLIP did not improve ADM and only traded GLIDE
performance. Content-conditioned residuals and a first V1/V2 depth
disagreement pilot were also weak. The spectral block added +0.0006 to CLIP on
OpenFake. The next screen must use a genuinely different measurement device,
a paired causal intervention, or a mechanism aimed specifically at the GAN
blind spot.
