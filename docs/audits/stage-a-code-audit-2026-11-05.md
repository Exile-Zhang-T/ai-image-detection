# Stage A: code-to-claim audit

Owner: Jiacheng Bao (JC). Date: 2026-11-05, Asia/Shanghai.
All code observations below refer to main commit `35774bdf002a4e4a98d7392841548debefd35862`. This is a static audit, not a Stage B protocol approval or a Stage C leakage test. Historical measurements remain DOCUMENTED-ONLY.

## 1. Acquisition and decoding

| Finding | Direct evidence | Consequence / next evidence |
|---|---|---|
| Five pilot downloads are shard 0 only | [fetch_data.py:20](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/fetch_data.py#L20) | README's three-shard reproduction needs explicit acquisition and pooling commands; current mirror metadata is not a historical run manifest. |
| Downloader verifies length when nonzero, not a digest | [fetch_data.py:47](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/fetch_data.py#L47) | If expected length is zero, byte-count verification is unavailable. Range response status/content-range are not validated in the reviewed resume path. No network-resume behavior was tested here. |
| `--url` is mentioned but not implemented in parser | [fetch_data.py:105](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/fetch_data.py#L105) | Documentation cannot serve as a working custom-shard command. |
| Decoder adapter is missing from tracked source | [src/aidetect tree](https://github.com/Exile-Zhang-T/ai-image-detection/tree/35774bdf002a4e4a98d7392841548debefd35862/src/aidetect); [import in verify_pipeline.py:22](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/verify_pipeline.py#L22) | Cannot inspect `iter_parquet` ordering, decode/skip policy, class mapping or identity fields. Restore with the implementation owner before runtime reproduction. |
| Data audit samples a prefix of successful decodes and silently skips decode exceptions/missing bytes | [audit_data.py:41](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/audit_data.py#L41), [audit_data.py:71](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/audit_data.py#L71) | Historical 600-image summaries need denominator, skip reasons and class-coverage evidence. No hash/deduplication or split check is performed by this audit path. |
| Cross-model extraction renames selected original bytes to numbered `.png` paths | [extract_crossmodel.py:21](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/extract_crossmodel.py#L21) | Extension alone does not verify original format. Archive member -> local file mapping is not persisted; existing outputs are skipped without digest checking. |

## 2. Current source/split/condition behavior

| Reviewed path | Observed behavior | Boundary |
|---|---|---|
| [multiseed_eval.py:51](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/multiseed_eval.py#L51) | Real and BigGAN independently permuted by NumPy RandomState, seeds 0-4 by default. Train `[:n//2]`, validation `[n//2:int(.65*n)]`, test `[int(.65*n):]`. ADM/GLIDE use all available target rows with the held-out real pool. Scaler fit on train, C chosen on seen-source validation. | Fixed BigGAN-to-target transfer, not a GenImage LOGO sweep. Source-image identities and class balance remain unverified. |
| [crossmodel_experiment.py:79](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/crossmodel_experiment.py#L79) | Pools real images from all five generator folders, fixes a 60/15/25 real split with seed 0, trains/validates on 80/20 prefixes of nonheld fake generators, tests on held generator fakes. | A LOGO loop is implemented here. It includes held-generator-associated real domains in the shared real training pool. This differs from holding out each generator's paired real domain. Check exact historical command before linking section 11's 0.407 mean to this script. |
| [progan_experiment.py:34](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/progan_experiment.py#L34) | Sorted local paths; seed-0 permutation with 60/15/25 random partition; last five alphabetic object classes are held out in a separate run, remaining classes split 80/20. | Random path is described as stratified in comments, but has no explicit stratification by label/class. It is a content holdout for a single generator, not LOGO. |
| [extract_clip_layers.py:37](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/extract_clip_layers.py#L37), [extract_dino.py:28](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/extract_dino.py#L28) | Canonical clean path: RGB -> 128x128 square Lanczos -> JPEG q90 -> RGB -> model processor. CLIP optionally flips after canonicalization. | Pillow/JPEG settings beyond quality and processor/model revisions are not pinned. Canonical 128px is an intermediate image, not necessarily the model's final tensor size. |
| [pilot_clip_probe.py:42](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/pilot_clip_probe.py#L42) | Alternative canonicalizer exposes size, resampling kernel and JPEG cycles, and can bypass canonicalization. | Cache filename alone is insufficient to identify preprocessing. Earlier bilinear/raw results must not be pooled with later Lanczos results. |
| [degradation_eval.py](../../scripts/degradation_eval.py) | `clean,jpeg70,down0.5,blur,noise` applied to native RGB before canonicalization; train clean real+BigGAN, test half-indices for each target condition. | Uses CLIP projected `global` + DINO patch std, not the layer-10 CLS extraction path. Its robustness measurements cannot automatically be attributed to the README's L10 final representation. Owner confirmation required; no model change made. |

These are observed existing rules, not endorsed final contracts. `source` = dataset/generator identity; `condition` = processing variant. Neither should be silently used as a substitute for a source-image ID or split ID.

## 3. Cache alignment and leakage risks

1. **Row identity is absent from reviewed CLIP/DINO cache writes.** [CLIP:107](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/extract_clip_layers.py#L107) and [DINO:70](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/extract_dino.py#L70) persist arrays and binary labels, not shard/row IDs or byte hashes. Pilot extraction additionally saves class IDs, which are not unique image IDs.
2. **Length truncation is not an identity join.** [fusion_pair.py:42](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/fusion_pair.py#L42) and [paired_systems.py:66](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/paired_systems.py#L66) take the minimum source length across caches and align by index. Equal length, consistent order and identical source bytes have not been demonstrated.
3. **Index splits do not exclude duplicate content.** A duplicate at two indices, a repeated source image across shards, or a processing variant can cross partitions despite disjoint index sets. Exact/perceptual identity checks are NOT-IMPLEMENTED-IN-REVIEWED-PATH for `audit_data.py` / `verify_pipeline.py`.
4. **Prefix selection can alter class/domain coverage.** Parquet audit uses prefix iteration; the unavailable adapter controls feature iteration. CNNDetection selects archive-order prefixes. Actual labels, domains and sample counts require approved input inspection.
5. **Representation naming needs cache evidence.** README calls L10 CLS 512-d; the layer extractor saves unprojected `hidden_states[L][:,0]`, whereas the generic CLIP extractor saves projected `image_embeds`. Record actual cache shapes/configuration with JT before relying on the stated concatenated dimension.
6. **Variants need grouped identity.** Flipped, recompressed, downsampled, blurred and noisy forms of the same input should remain attached to a stable parent identity when future split/control rules are approved. Current variant-to-parent joins are UNVERIFIED.

No actual leak or misaligned sample has been demonstrated in Stage A; these are missing guarantees and concrete code risks.

## 4. What the historical verification does and does not prove

[`docs/verification.md`](../verification.md) is unchanged. Its results have not been rerun successfully here.

- The nominal 19 outcomes expand metric checks, per-cache checks, five index-split seeds, two controls, two CLIP invariance checks and two spectral checks. This is not a universal 19-item artifact certificate.
- [Cache label alignment:87](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/verify_pipeline.py#L87) compares lengths of available label/probe arrays. Missing pairs are excluded from the generator; an empty comparison set can satisfy `all`. No semantic label, cross-cache identity, duplicate-content or three-shard coverage assertion is present there.
- Cache checks name `features_canon128_lanczos.npz`, `features_clip_layers_fine.npz`, `features_dino.npz`, not README's pooled `features_3shard.npz`. A default missing cache can subsequently cause an uncaught load error before a final summary.
- [Shuffle control:112](https://github.com/Exile-Zhang-T/ai-image-detection/blob/35774bdf002a4e4a98d7392841548debefd35862/scripts/verify_pipeline.py#L112) fits scaling and the shuffled-label classifier on all X and scores the same X against original labels. This is an in-sample randomized-label sanity check; it is not a held-out leakage test for the production split.
- Real-vs-real control uses separate row indices for fit/evaluation, which is useful, but does not hash-check unique source identities. Near-chance controls alone cannot rule out all leakage pathways.
- CLIP checks use 12 BigGAN shard-0 inputs and a specific feature/device path. They do not establish invariance for every cache, DINO path, shard or processor revision.

Stage B should agree applicability labels and input contracts; Stage C should implement/run approved controls; Stage E should reconcile the 19 records artifact by artifact. Stage A only identifies the gaps.

## 5. Claim and document drift

| Claim location | Evidence level and conflict to reconcile |
|---|---|
| README: three-shard pooled final numbers | DOCUMENTED-ONLY. `fetch_data --pilot` is single-shard; cache pooling command/input manifest is not in the reviewed reproduction sequence. |
| `docs/verification.md`: one shard remains a gap; fusion/PCA/layer conclusions | DOCUMENTED-ONLY for the stated historical protocol. Results section 17 and README explicitly qualify/reverse several single-shard conclusions. Preserve dates and scope rather than overwrite old results. |
| `experiments/summary_metrics.json` | The only tracked experiment JSON. Its note says layers/PCA/fusion use two-shard data, while replication has a three-shard pooled row and README attributes final fusion to three shards. Resolve per-block lineage before citing. |
| Summary JSON numeric overlap with README | Agreement of rounded numbers is not independent reproduction. Referenced detailed run JSONs and feature caches are git-ignored/unavailable in this checkout. |
| `paper/main.tex` one-shard / three-shard descriptions | Contains both earlier single-shard setup/limitations and later three-shard conclusions. YR should confirm scope labels in a later authorized paper update. No paper changes here. |
| Research plan identity split and duplicates | Planned requirements, not proof of implementation; reviewed audit/verification paths do not enforce them. |

## 6. Review requests for subsequent authorized work

- JT: confirm intended final representation, expected CLS/cache dimensions and whether robustness evidence applies to that frozen configuration.
- LJ: confirm ownership/location of `aidetect.data`, iteration/skip policy and input identity contract before any adapter/CLI change.
- BK: supply ablation input/cache/split manifests for later Stage E cross-review; no ablation implementation was altered.
- YR: confirm per-table shard/condition labels and primary numerical sources before paper material is revised.
- JC: assemble stable sample/source identifiers, exact acquisition/merge commands, local hashes, class coverage and license provenance after inputs and next stage are authorized.

These requests are recorded for PR review, not sent outside the authorized project PR and not treated as resolved.


## 7. Post-merge review — 2026-11-17

[The current-code review and validation](stage-a-report-2026-11-05.md#11-post-merge-review--2026-11-17) resolve the tracked-adapter and adapter-import blockers on main at `4ac8f15`. The decoder findings above remain observations about the November 5 baseline. JT's WildFake 30k index check and exporter correction apply to the current native-DINO handoff. Historical GenImage row identity, pool membership, cache bytes and original adapter revision remain UNVERIFIED.
