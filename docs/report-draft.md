# What Are We Measuring? A Controlled Study of AI-Generated Image Detection under Generator Shift

**Technical report draft** — MAIE5421 / ARIN5201, Fall 2026

> Status: working draft. All numbers are from the experiments in this repository and are
> reproducible from `scripts/` and the cached features. Numbers marked *(pilot)* use one
> shard per generator and should be re-run at full scale before submission.

---

## Abstract

Detectors for AI-generated images are commonly evaluated on benchmarks that pair real
images with outputs from several generators, and conclusions about "generalisation to
unseen generators" are drawn from differences between those pairs. We show that, on
two widely used benchmarks, the measured generalisation is dominated by properties of
the benchmark rather than by generative artefacts. Three confounds are quantified:
file container and native resolution, the resampling kernel used in preprocessing, and
the pairing of each generator with a different real-image domain.

After controlling these confounds we find that a frozen CLIP representation, taken
from an intermediate layer rather than the final one, is the strongest single
detector. Reducing it to 64 whitened principal components improves the hardest unseen
generator by 0.022 AUROC (paired bootstrap p = 0.037); concatenating DINOv2 patch
statistics adds 0.034 (p < 0.001), and combining both reaches 0.896. Trivial global image statistics and
scale-invariant spectral shape, which appear highly informative on the raw GenImage
mirror, fall to chance on a matched-size benchmark. The transferable signal is
low-dimensional, lives in intermediate layers, and is better served by a
well-conditioned representation than by a more elaborate classifier.

---

## 1. Introduction

A detector that reports 99% accuracy on synthetic images from a generator it has seen
is of limited practical value. The interesting question is what happens on the next
generator. Benchmarks such as GenImage and CNNDetection are built to answer that
question, and a large literature reports cross-generator accuracy on them.

This report starts from a different premise: before comparing detectors, establish
what the benchmark itself contributes. We ran a sequence of controls, each of which
changed the measured result by an amount comparable to, or larger than, the
improvements reported in the literature:

1. On the GenImage mirror, real images are JPEG at roughly 500x377, while synthetic
   images are PNG at 128 or 256. Container format and resolution alone separate the
   classes perfectly.
2. After equalising format and size, the resampling kernel remains a confound. Switching
   from bilinear to antialiased Lanczos changes unseen-generator AUROC by up to 20 points.
3. In the CNNDetection cross-model set, each generator is paired with a different real
   domain (indoor scenes, baseball, portraits, cats, horses). Leave-one-generator-out
   therefore shifts the real distribution as well.

Once these are controlled, a simpler and more defensible picture emerges. A frozen CLIP
feature from layer 10 is the strongest single representation; a matched-size ProGAN
control shows that it generalises to object classes it has never seen (0.924 AUROC)
while trivial statistics and spectral shape are at chance; and the transferable signal
occupies roughly 64 dimensions, which we exploit with PCA followed by whitening.

The contributions are therefore:

- a quantified audit of three benchmark confounds that can reverse conclusions;
- a matched-size control isolating genuine detection ability;
- a layer-wise analysis showing that intermediate CLIP layers transfer better than
  the final embedding;
- a simple, well-conditioned pipeline (layer 10, PCA-64, whitening, linear rule) that
  reaches 0.879 ADM and 0.949 GLIDE AUROC on unseen generators, and 0.896 with a
  DINOv2 patch-statistics branch;
- several negative results: spectral cues are low-rank and generator-dependent,
  horizontal-flip TTA is ineffective, and LDA/QDA do not help until the representation
  is conditioned.

---

## 2. Related Work

**Foundation-model detectors.** Recent work replaces handcrafted forensic features
with frozen or lightly adapted visual encoders, including CLIP and DINOv3. The
2026 literature increasingly asks what these features encode rather than proposing
new heads. Our layer analysis belongs to that line.

**Artefact and spectral cues.** Upsampling traces, periodic spectral peaks and noise
residuals remain the classical signal for GAN detection. Recent work documents that
these cues are generator-specific and that some apparently complementary residual
signals are redundant. We quantify both effects.

**Benchmark bias.** "Fake or JPEG?" (Grommelt et al., ECCV Workshops 2024) documents
container and processing biases in generated-image datasets. Our audit reproduces the
effect at the level of an individual benchmark mirror and extends it to resampling
kernel and real-domain pairing.

---

## 3. Benchmark Audits

### 3.1 Container and resolution

600 images per source, sampled from the public GenImage mirror:

| source | median size | format | median bytes | median pixel std |
|---|---|---|---|---|
| ImageNet val (real) | 500 x 377 | JPEG | 129.3 KB | 0.188 |
| BigGAN | 128 x 128 | PNG | 22.5 KB | 0.107 |
| VQDM | 256 x 256 | PNG | 91.9 KB | 0.135 |
| ADM | 256 x 256 | PNG | 138.7 KB | 0.208 |
| GLIDE | 256 x 256 | PNG | 61.9 KB | 0.148 |

Real images are JPEG and every synthetic source is PNG. Resolution also splits by
generator. A classifier can separate the classes from the container alone.

On the large pilot, a raw pipeline gives CLIP AUROC 1.000 on seen BigGAN, 0.888 on
ADM and **0.999** on GLIDE. After canonicalising to 128x128 with Lanczos it gives
0.995 / 0.855 / **0.920**. The eight-point GLIDE gap is a container/resolution
artefact. ADM is less affected, and raw spectral features actually become *worse* on
ADM (0.557 raw vs 0.694 controlled): the raw pipeline encodes a resolution difference
that reverses the decision rule.

### 3.2 Resampling kernel

Equalising size still leaves a choice of interpolation kernel. With BigGAN native at
128 and ADM/GLIDE native at 256, bilinear downsampling creates scale-dependent
aliasing that the detector learns as a shortcut.

CLIP global, unseen-generator AUROC, 3,000 real / 4,000 BigGAN / 3,000 unseen:

| canonical size | kernel | ADM | GLIDE |
|---|---|---|---|
| 96 | bilinear | 0.762 | 0.926 |
| 128 | bilinear | 0.657 | 0.716 |
| 256 | bilinear | 0.698 | 0.989 |
| 96 | Lanczos | 0.823 | 0.930 |
| 128 | Lanczos | 0.855 | 0.920 |
| 256 | Lanczos | 0.803 | 0.996 |

The 128-bilinear cell is an outlier because BigGAN is native at that size while the
other sources are downsampled. With antialiasing the result is stable across 96-256.
The choice of preprocessing is not a detail; it can change the headline claim.

![Preprocessing grid](figures/fig1_preprocessing_grid.png)

**Figure 1.** CLIP global AUROC for every combination of canonical size and resampling
kernel. The 128-bilinear cell is an artefact of BigGAN being native at 128 while ADM and
GLIDE are downsampled.

### 3.3 Real-domain pairing

The CNNDetection cross-model set provides 100 real and 100 fake images for each of five
generators at 256x256 PNG. The real images are not shared:

| generator | real domain |
|---|---|
| BigGAN | indoor scenes |
| GauGAN | baseball fields |
| StarGAN | portraits |
| StyleGAN | cats |
| StyleGAN2 | horses |

Within a generator, CLIP averages 0.913 AUROC across the five domains. Leaving each
generator out and training on the other four gives 0.407, and as low as 0.191 on
StyleGAN: below chance. The fold does not test generator shift alone; it tests a
simultaneous domain shift.

**Recommendation.** Cross-generator benchmarks must share the real-image distribution
across generators, or report the real-domain shift explicitly.

---

## 4. Method

### 4.1 Frozen features

We use CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) and DINOv2-small
(`facebook/dinov2-small`), both frozen. Images are canonicalised to 128x128 with
Lanczos resampling and re-encoded as JPEG quality 90 before feature extraction. For
CLIP we retain the CLS token and the mean and standard deviation of the patch tokens.

### 4.2 Layer selection

The final layer is optimised for image-text alignment. We extract CLS features from
layers 4, 6, 8, 9, 10, 11 and 12 in a single forward pass and evaluate each under the
same splits.

### 4.3 Conditioning

We fit PCA on **raw training features** and retain 64 components, then whiten the
components. This ordering matters: standardising before PCA changes the basis and
performs worse. The PCA is unsupervised and fitted on the training split only.

### 4.4 Decision rule

All rules are trained on real plus BigGAN (the seen generator) and evaluated on
held-out real images paired with unseen generators. We compare L2 logistic regression,
shrinkage LDA, regularised QDA, nearest centroid and k-NN.

### 4.5 Fusion

The CLIP block and the DINOv2 patch-statistics block are standardised separately
before concatenation, because their scales differ by an order of magnitude. Optional
joint PCA is applied after block standardisation.

---

## 5. Experiments

### 5.1 Setup

- Real: ImageNet validation, one shard (3,334 images, 67 classes).
- Synthetic: GenImage mirrors, one shard each for BigGAN, VQDM, ADM and GLIDE.
- Seen generator: BigGAN. Unseen: ADM and GLIDE.
- Canonicalisation: 128x128, Lanczos, JPEG q90.
- Split: 50% train, 15% validation, 35% test; five random seeds.
- Metric: AUROC, reported as mean +- standard deviation across seeds.

### 5.1.1 Validation controls

Before interpreting any result we ran a 19-check verification suite
(`scripts/verify_pipeline.py`); all checks pass. The two decisive controls are:

| control | expected | observed |
|---|---|---|
| shuffle labels, retrain (20 shuffles) | AUROC = 0.5 | **0.494** |
| split real images into two arbitrary halves, train/test | AUROC = 0.5 | **0.481** |

Additional checks cover train/validation/test disjointness for all five seeds, CLIP
determinism across repeated calls, batch-size invariance (max difference 9.5e-7), and a
synthetic sinusoid whose spectral peak is recovered at 0.701 of Nyquist against an
expected 0.700. Details are in `docs/verification.md`.

Paired bootstrap (800 resamples per seed) supports the layer conclusion only in part:
layer 10 beats layer 8 significantly on GLIDE (+0.041, CI [0.032, 0.049]) but not on
ADM (+0.010, CI [-0.000, 0.020]); layer 10 beats layer 12 significantly on ADM
(+0.033, CI [0.023, 0.044]). We therefore describe layers 10-11 as a plateau rather than
claim a precise optimum.

### 5.2 Main results

| features | seen BigGAN | unseen ADM | unseen GLIDE |
|---|---|---|---|
| CLIP global (projected) | 0.995 | 0.833 | 0.928 |
| CLIP patch mean | 0.987 | 0.740 | 0.846 |
| CLIP patch std | 0.962 | 0.735 | 0.825 |
| spectral (raw) | 0.957 | 0.694 | 0.918 |
| DINOv2 CLS | 0.995 | 0.733 | 0.847 |
| DINOv2 patch std | 0.983 | 0.788 | 0.795 |

The seen-generator number overstates practical performance by roughly 12-16 AUROC
points. Reporting it alone would be misleading.

### 5.3 Layer-wise transfer

| layer | seen | ADM | GLIDE |
|---|---|---|---|
| 8 | 0.999 | 0.843 | 0.896 |
| 9 | 0.999 | 0.810 | 0.905 |
| 10 | 0.999 | 0.857 | 0.939 |
| 11 | 0.997 | 0.859 | 0.937 |
| 12 | 0.997 | 0.821 | 0.931 |

Layers 10-11 form a plateau. Using the final layer costs about 3.5 points on ADM.

![Layer-wise transfer](figures/fig2_layer_transfer.png)

**Figure 2.** Transfer by CLIP layer. The shaded region marks the 10-11 plateau.

Three candidate mechanisms were tested and none fully explains the ranking. The cosine
between the BigGAN and ADM mean-shift directions *decreases* with depth (0.43 at layer
4 to 0.18 at layer 12) while transfer improves. Oracle separability peaks at layer 8
(0.991), and a zero-training BigGAN direction also transfers best at layer 8 on ADM
(0.797), yet the trained probe is best at layer 10. The mechanism is not a single
linear statistic.

### 5.4 Dimensionality

PCA on layer-10 features, fitted on training data only:

| dims | seen | ADM | GLIDE |
|---|---|---|---|
| 16 | 0.961 | 0.759 | 0.918 |
| 32 | 0.986 | 0.834 | 0.950 |
| **64** | 0.995 | **0.880** | 0.946 |
| 128 | 0.997 | 0.853 | 0.933 |
| 256 | 0.999 | 0.846 | 0.927 |

The transferable signal is low-dimensional but not tiny. Sixty-four components improve
ADM by 2.5 points over the full feature while leaving in-distribution performance at
0.995. Extra dimensions help in-distribution and hurt transfer.

A paired bootstrap puts this on firmer ground: the gain is **+0.022 on ADM
(95% CI [0.014, 0.029], p = 0.037)** and is **not significant on GLIDE**. It appears
only when PCA is fitted on raw features and the components are subsequently whitened;
standardising before PCA yields no gain (p = 0.62). The ordering is part of the method.

![PCA sweep](figures/fig3_pca_sweep.png)

**Figure 3.** Retained principal components versus AUROC. Transfer peaks at 64
components while in-distribution accuracy continues to improve.

### 5.5 Decision rules

At 512 dimensions, logistic regression beats LDA (0.855 vs 0.826 on ADM), which we
initially interpreted as evidence against generative classifiers.

After PCA-64 and whitening the picture changes:

| rule | seen | ADM | GLIDE |
|---|---|---|---|
| logistic regression | 0.995 | 0.876 | 0.943 |
| LDA | 0.995 | 0.879 | 0.949 |
| nearest centroid | 0.995 | 0.879 | 0.949 |
| QDA (reg=0.9) | 0.995 | 0.798 | 0.930 |
| k-NN (k=15) | 0.984 | 0.785 | 0.867 |

Nearest centroid becomes exactly LDA after whitening, since Euclidean distance to a
centroid equals Mahalanobis distance with a shared covariance. The earlier LDA failure
was covariance-estimation noise in 512 dimensions, not a property of the generative
objective.

### 5.6 Fusion

| system | seen | ADM | GLIDE |
|---|---|---|---|
| CLIP layer 10 | 0.999 | 0.857 | 0.939 |
| DINOv2 patch std | 0.983 | 0.788 | 0.795 |
| concatenation | 0.999 | 0.889 | 0.949 |
| concatenation, block-standardised, PCA-64 | 0.998 | **0.896** | 0.932 |

The weaker branch is complementary on the hardest generator. Naive joint PCA without
block standardisation collapses to 0.793, because the higher-variance block dominates
the principal directions.

Paired bootstrap: the concatenation gain on ADM is **+0.034 (95% CI [0.027, 0.041],
p < 0.001)**. The GLIDE change (+0.007) is not significant. The fused PCA-64 variant
gains **+0.039 on ADM (p < 0.001)** but loses **-0.007 on GLIDE (p = 0.008)**, a real
cost rather than noise.

![Fusion](figures/fig4_fusion.png)

**Figure 4.** Fusion of CLIP layer 10 with DINOv2 patch statistics. Concatenation helps
ADM; PCA-64 after block standardisation gives the best ADM result at a small GLIDE cost.

### 5.7 Why ADM is hard: the evidence is orthogonal to what BigGAN teaches

ADM is not intrinsically hard. With an oracle direction its AUROC is 0.945, essentially
the same as GLIDE (0.940). The difficulty is transfer.

Decompose each target's mean-shift direction `delta_g` into a component along the
BigGAN direction `u_bg` and an orthogonal residual:

| target | cos(BigGAN) | orthogonal fraction | AUROC, shared | AUROC, residual | AUROC, oracle |
|---|---|---|---|---|---|
| BigGAN | 1.000 | 0.000 | 0.890 | - | 0.890 |
| ADM | 0.215 | **0.954** | 0.678 | **0.938** | 0.945 |
| GLIDE | 0.685 | 0.530 | 0.877 | 0.937 | 0.940 |

**95.4% of ADM's mean-shift energy is orthogonal to the BigGAN direction.** The shared
component alone reaches only 0.678, while the orthogonal residual reaches 0.938. The
information is present, but a detector trained on BigGAN has no way to learn that
direction.

GLIDE is the opposite case: only 53% of its shift is orthogonal, and the shared
component alone already gives 0.877. This explains the entire transfer gap between the
two unseen generators without appealing to "ADM looks more real".

A trained probe reaches 0.855 on ADM, higher than the 0.678 shared-direction score, so
the probe does recover some residual structure through its trained boundary. But it
cannot recover the full 0.938, because the remaining direction was never supervised.

![Shift decomposition](figures/fig5_shift_decomposition.png)

**Figure 5.** Decomposition of each target's mean-shift direction. ADM's evidence is
almost entirely orthogonal to the training generator; GLIDE's is roughly half shared.
The dashed line is the oracle AUROC with the target's own direction.

### 5.8 A transfer curve across five generators

We repeated the decomposition for five unseen generators (layer 10):

| target | n | cos(BigGAN) | orthogonal | shared direction | residual | oracle | trained probe |
|---|---|---|---|---|---|---|---|
| ADM | 3000 | 0.215 | 0.954 | 0.678 | 0.938 | 0.945 | 0.851 |
| GLIDE | 3000 | 0.685 | 0.530 | 0.877 | 0.937 | 0.940 | 0.937 |
| VQDM | 3000 | 0.724 | 0.475 | 0.800 | 0.828 | 0.868 | 0.806 |
| MidJourney | 403 | 0.335 | 0.887 | 0.741 | 0.962 | 0.948 | 0.536 |
| Wukong | 1032 | 0.041 | 0.998 | 0.582 | 0.992 | 0.992 | 0.466 |

Across the five targets, the orthogonal fraction predicts the shared-direction AUROC
with Spearman **-0.90** (p = 0.037) and the residual AUROC with **+0.90** (p = 0.037).
The relationship with the trained probe is much weaker (Spearman -0.50, p = 0.39).

Two observations matter:

1. **The geometry predicts accessibility, not the final detector.** How much of a
   target's signal can be reached from the training direction follows cleanly from the
   decomposition.
2. **The trained probe introduces its own variance.** On MidJourney and Wukong it is
   *worse* than the simple shared direction (0.536 vs 0.741; 0.466 vs 0.582), and on
   Wukong it falls below chance. A learned boundary can become too specialised.

![Transfer curve](figures/fig6_transfer_curve.png)

**Figure 6.** Orthogonal fraction versus transfer for five unseen generators. Blue
circles: the BigGAN mean-shift direction; red squares: the trained probe. The monotone
trend is clear for the direction and much noisier for the probe.

Caveats: five points only, and the MidJourney shard contains 403 images. The correlations
are suggestive rather than conclusive, and are reported with Spearman rather than
Pearson because the relationship need not be linear.

---

## 6. Discussion

### 6.1 What generalises

CLIP features from layers 10-11 carry a genuinely transferable signal. On a matched-size
ProGAN benchmark they reach 0.962 in-distribution and 0.924 on five object classes that
were never seen during training, while 40 global image statistics and scale-invariant
spectral shape are at chance (0.53-0.55 and 0.50-0.52 across the two protocols).

The signal is low-dimensional. Sixty-four whitened components capture it; extra
dimensions improve in-distribution accuracy but reduce transfer.

### 6.2 What does not

- Spectral cues are not a portable fingerprint. On GenImage they are low-rank: two
  directions capture 98-99.8% of the mean shift, and removing them costs 12-20 AUROC
  points. After scale normalisation their directions become nearly identical across
  generators (cosine 0.978-0.989), but their discriminative power on ADM falls.
- Fusion is not universally beneficial. CLIP + spectral shape helps GLIDE but not ADM;
  CLIP + DINOv2 patch statistics helps ADM but not GLIDE.
- Test-time horizontal-flip augmentation is ineffective (+0.002, within noise).
- A more expressive classifier does not help once the representation is conditioned.

### 6.3 Implications for benchmarking

The four benchmark confounds we found each changed the measured result by more than
most reported architectural gains:

| confound | effect |
|---|---|
| container / resolution | GLIDE 0.999 -> 0.920 |
| resampling kernel | ADM 0.657 -> 0.855 |
| real-domain pairing | CLIP 0.913 -> 0.407 |
| spectral shortcut | trivial statistics 0.70-0.82 on GenImage, 0.53 on ProGAN |

Detector comparisons should report the preprocessing pipeline, the native size and
format of every source, and whether real images are shared across generators. Without
these, a cross-generator number is not interpretable.

---

## 7. Limitations

- One shard per generator; the full distributions may differ.
- The ProGAN control is a single generator. It tests content generalisation, not
  generator generalisation.
- The CNNDetection subset is 100 images per class; its cross-domain folds are noisy.
- ADM is consistently the hardest unseen generator. We do not yet have a satisfying
  explanation beyond its spectral statistics being closest to real.
- No unseen GAN is tested; GenImage's only GAN in the used subsets is BigGAN, which is
  the training generator.
- All experiments use frozen features and linear or covariance-based heads. End-to-end
  fine-tuning is out of scope for this study.

---

## 8. Conclusion

On two common benchmarks, a substantial part of what looks like cross-generator
generalisation is benchmark construction: container format, native resolution,
resampling kernel, and the pairing of generators with different real domains. After
controlling these, a frozen CLIP representation from layer 10, reduced to 64 whitened
components, is a strong and simple detector; adding a small DINOv2 patch-statistics
branch improves the hardest unseen generator to 0.896 AUROC. The transferable signal
is low-dimensional, and elaborate decision rules do not improve on a well-conditioned
linear boundary.

The broader lesson is methodological. Before asking which detector generalises, ask
what the benchmark is measuring.

---

## References

1. U. Ojha, Y. Li, Y. J. Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023.
2. C. Tan et al. Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection. CVPR 2024.
3. S. Yan et al. A Sanity Check for AI-generated Image Detection. ICLR 2025.
4. S. Cheng et al. CO-SPY: Combining Semantic and Pixel Features to Detect Synthetic Images by AI. CVPR 2025.
5. M. Zhu et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. NeurIPS Datasets and Benchmarks 2023.
6. P. Grommelt et al. Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets. ECCV Workshops 2024.
7. S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. CNN-Generated Images Are Surprisingly Easy to Spot... For Now. CVPR 2020.
8. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
9. H. Touvron et al. Training Data-Efficient Image Transformers & Distillation Through Attention. ICML 2021.
10. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.
