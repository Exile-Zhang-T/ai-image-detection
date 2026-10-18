# Theory Notes: What Makes a Detector Transfer?

These notes define the quantities we will estimate experimentally. They are a working
framework, not a finished theory.

## 1. Setup

Let `f: X -> R^d` be a frozen encoder (CLIP, DINO, or a handcrafted feature map). For an
image `x` with content class `c` and generator `g`, write the feature as a random vector
`Z = f(x)` with distribution `P_g`.

`g = 0` denotes real images; `g = 1..G` denote generators. A linear detector is a
direction `w` with score `s(x) = w^T f(x)`.

## 2. Two sources of mean shift

Define the **generator shift direction**

```
delta_g = E[Z | g] - E[Z | real]
```

and the **content shift directions**

```
Delta_c = E[Z | c] - E[Z],      c = 1..C.
```

Let `C = span{Delta_c}` be the content subspace, with orthogonal projector `Pi_C`.

### Confounding index

```
kappa_g = || Pi_C delta_g || / || delta_g ||  in [0, 1]
```

If `kappa_g` is close to 1, most of the generator's mean shift lies in directions that
content classes already explain. A probe trained on such a shift is partly measuring
content, and its cross-generator behaviour should be interpreted accordingly.

**Testable prediction (H1):** removing `Pi_C delta_g` from the features before training
reduces in-distribution accuracy but changes cross-generator accuracy in a predictable
way. If cross-generator accuracy is unchanged, the detector was not using content.

## 3. Cross-generator transfer

Under a shared-covariance Gaussian model `P_g = N(mu_g, Sigma)`, the optimal linear
discriminant between real and generator `g` is

```
w_g ∝ Sigma^{-1} delta_g.
```

For a probe trained on `g` and evaluated on `h`, the expected margin along `delta_h` is
proportional to

```
cos theta_{g,h} = <delta_g, delta_h> / (||delta_g|| ||delta_h||)
```

in the isotropic case, and to the corresponding `Sigma^{-1}`-inner product in general.

**Testable prediction (H3):** cross-generator AUROC increases with `cos theta_{g,h}`.
With one training generator and several test generators we can estimate this relation
directly. A positive relation means generator shift directions are partially shared; a
flat relation means each generator has an idiosyncratic signature and no linear probe
can transfer.

This matters for the "complementary cues" story: two feature families are only useful
if their shift directions are **not** collinear *and* each transfers.

## 4. Redundancy of two feature blocks

Let `A` be semantic features (CLIP) and `B` spectral features. The question "are they
complementary?" is not answered by showing that both beat chance. Define

```
I(B; y | A) = I((A,B); y) - I(A; y).
```

If this conditional mutual information is near zero, `B` adds nothing once `A` is known,
regardless of how well `B` performs alone. We estimate it with a k-NN estimator on a
subsample, and cross-check with:

- canonical correlation between `A` and `B`;
- per-image error overlap (Jaccard of misclassified sets);
- the change in AUROC when the two score vectors are fused.

**Prediction (H2):** on GenImage the two blocks are substantially redundant, consistent
with recent negative results on camera-noise residuals. If so, the honest conclusion is
that "different" does not imply "complementary".

## 5. Risk control under generator shift

Let `s(x)` be the detector score and `tau` a threshold. The false-positive rate on
generator `h` is

```
FPR_h(tau) = P(s(x) > tau | real, generator h).
```

A threshold calibrated on generator `g` gives no guarantee for `h`. With `n`
calibration samples, the DKW inequality gives, with probability at least `1 - delta`,

```
FPR_h(tau) <= FPR_hat_h(tau) + sqrt(log(1/delta) / (2n)).
```

For `H` candidate generators a union bound replaces `delta` by `delta / H`.

**Prediction (H4):** a threshold chosen by worst-case empirical FPR over calibration
generators satisfies the bound on held-out generators at a measurable coverage cost.
We will report the coverage-FPR Pareto frontier rather than a single operating point.

## 6. What would falsify each hypothesis

| Hypothesis | Falsified if |
|---|---|
| H1 content shortcut | removing the content subspace does not change accuracy at all |
| H2 redundancy | `I(B; y | A)` is large and fusion improves AUROC substantially |
| H3 transfer via shift alignment | cross-generator AUROC is uncorrelated with `cos theta` |
| H4 risk control | held-out FPR exceeds the DKW bound at the stated confidence |

Negative results are reported with the same prominence as positive ones.
