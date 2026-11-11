# Required Data Protocol for the Next Round

The current GenImage shard partition is not a clean generalization benchmark:
real-only CLIP/DINO features identify shard pairs with AUROC 0.998–1.000, and
pooled random re-sharding recovers ADM/GLIDE performance to 0.877/0.866 while
the original shard split collapses. The next dataset must remove this batch
nuisance by construction.

## Acceptance criteria

1. **Randomized shards:** assign examples to train/validation/test shards by a
   recorded random seed after acquisition, not by source-file batch.
2. **Generator balance:** every shard contains the same generator families and
   roughly the same class/prompt distribution.
3. **Content pairing:** when possible, include matched prompts/classes across
   real and fake families, or explicitly report the content-distance control.
4. **Pipeline control:** all samples pass through identical canonical resize
   and JPEG settings; report native-resolution and native-container results
   separately.
5. **Mandatory audits:** run a shard-identifiability classifier on real-only
   features, a real-vs-real control, label-shuffle control, and a random
   re-shard control before reporting AUROC.
6. **Evaluation:** leave-one-generator-out and leave-one-shard-out, with five
   seeds, confidence intervals, ECE, and TPR at fixed FPR.

## Round-2 protocol lessons

- **Threshold source:** set the deployment threshold on validation reals only.
  Setting the 99th percentile on test reals makes FPR≈1% by construction and
  hides domain shift.
- **Family vs version:** report “new version of a seen family” separately
  from “new family.” OpenFake’s pooled 0.959 is 0.965 on 543 seen-family
  versions but 0.904 on 66 new-family samples.
- **WildFake metadata:** `group` is the generator or real source; `family` is
  the transform family (JPEG/Blur/Noise/...). Never group by `family`.
- **Balanced pooling:** WildFake has 26 generators but only six GANs. A pooled
  mean is dominated by diffusion; always report GAN/diffusion/other macro
  means and the worst generator.
- **Content/source controls:** a real-source classifier on the candidate
  feature block is mandatory. OpenFake spectral features reached 0.804 on
  real-source classification while detecting fakes at only 0.65.
- **Real-world stress test:** include a non-benchmark real-image split
  (OpenFake Reddit) and report FPR at a fixed nominal threshold.
- **Zero-shot vs few-shot:** report them separately. A few labeled examples
  can cover some generators cheaply (StarGAN/DF-GAN) but not others
  (StyleGAN needs hundreds); never present a few-shot result as zero-shot
  generalization.
- **Real-image leakage:** split real sources by group×condition too. Using
  the same FFHQ/CelebA-HQ rows for training and testing inflated an early
  RandomForest patch result to 0.941; after a disjoint split it was 0.776.
  Every patch/gate result must be rerun with disjoint real rows.

## Decision rule

Do not claim a new detector if its advantage disappears under randomized
shards, generator balance, or content matching. If those controls pass, then
optimize representation and calibration; otherwise the result is a batch
artifact.
