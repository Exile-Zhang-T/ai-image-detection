# Data and Shard Audit

This audit supports the multi-generator/shard conclusion.

## Added data

| source | shard | rows | verified bytes |
|---|---:|---:|---:|
| VQDM | 2 | 5,063 | 608,048,956 |
| MidJourney | 1 | 403 | 476,053,571 |
| Wukong | 1 | 1,032 | 519,691,475 |
| MidJourney | 2 | 403 | 518,075,630 |
| Wukong | 2 | 1,032 | 524,278,618 |

All files were read with PyArrow after download. Incomplete HTTP transfers
were resumed and not treated as valid data until the final parquet metadata
matched the expected row count and size.

## Controlled feature protocol

- Images are resized to 128x128 with Lanczos and re-encoded as JPEG q90.
- Representation is CLIP ViT-B/32 layer-10 CLS (768d) concatenated with DINOv2
  patch-token std (384d).
- Source splits are deterministic by source ordering and seed.
- ADM and GLIDE are never used to fit the source classifier in the transfer
  experiment.

## Confound result

The same-shard shard-1 multi-generator result was 0.970/0.989 ADM/GLIDE.
With independent source splits, training on shard 1 and testing shard 2
dropped to 0.760/0.804. BigGAN-only on the same cross-shard protocol was
0.791/0.823.

This is a shard-coupled effect, not evidence for a general multi-generator
detector. The result is retained as the decisive negative control for the
second-round hypothesis.

## Shard identifiability

Pairwise shard classifiers on **real images only** reached 0.998–1.000 AUROC
for every available source. This means the frozen representation contains a
near-perfect batch/shard identifier even when the real/fake label is fixed.
The cross-shard failure is therefore a dataset-level confound, not merely a
classifier-capacity issue.

## Pooled control

Pooling the three shards and randomly re-splitting gives ADM **0.877** and
GLIDE **0.866**. This removes the original batch partition and recovers much
of the performance, confirming that the original shard split is a dominant
experimental variable.

The full leave-one-generator-out across shards 0/1/2 confirms that same-shard
diversity improves held-out MidJourney/Wukong detection, but does not rescue
cross-shard ADM/GLIDE. See `results/full_leaveout.json`.

## Next high-value experiment

Acquire MidJourney and Wukong shard 2 as well, then repeat the same
leave-one-generator-out protocol with every family represented in every shard.
If that still fails, keep the result as a distribution-shift audit and stop
spending time on single-image feature/backbone variants.
