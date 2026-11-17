# Initial Data Manifest

Owner: **Jiacheng Bao (JC), Data & Evaluation Governance**
Audit date: **2026-11-05 (Asia/Shanghai)**
Repository baseline: [`35774bdf002a4e4a98d7392841548debefd35862`](https://github.com/Exile-Zhang-T/ai-image-detection/tree/35774bdf002a4e4a98d7392841548debefd35862)
Scope: **Stage A**. This is a source/configuration inventory, not a new experiment or a final Dataset Table.

## Evidence vocabulary

| Status | Meaning |
|---|---|
| VERIFIED-METADATA | A source service returned the recorded metadata during this audit; no local image bytes were checked. |
| VERIFIED-CODE | Behavior/configuration is visible in tracked code at the baseline; runtime success is not implied. |
| DOCUMENTED-ONLY | A repository document or consolidated result states it; not reproduced here. |
| UNVERIFIED | Required evidence, data, identity mapping or runtime result is unavailable. |
| NOT-IMPLEMENTED-IN-REVIEWED-PATH | The reviewed implementation does not perform the named check; this is not a claim about untracked work on a teammate's machine. |

## 1. Configured sources and pilot shards

The five pilot URLs are literal entries in [`scripts/fetch_data.py`](../scripts/fetch_data.py), mirrored by [`scripts/audit_data.py`](../scripts/audit_data.py). Local paths are under `data/raw/<folder>/`. Filename totals denote storage shards, **not** experiment sample counts or evaluation folds.

| Source / binary label | Hugging Face mirror | Pilot filename | Upstream split name | Role evidenced by code |
|---|---|---|---|---|
| ImageNet real / 0 | [Tsomaros/Imagenet-1k_validation](https://huggingface.co/datasets/Tsomaros/Imagenet-1k_validation) | `validation-00000-of-00015.parquet` | `validation` | Shared real pool in GenImage transfer experiments |
| BigGAN / 1 | [bitmind/GenImage_BigGAN](https://huggingface.co/datasets/bitmind/GenImage_BigGAN) | `train-00000-of-00008.parquet` | `train` | Seen synthetic training/validation/test source |
| VQDM / 1 | [bitmind/GenImage_VQDM](https://huggingface.co/datasets/bitmind/GenImage_VQDM) | `train-00000-of-00032.parquet` | `train` | Pilot audit and optional CLIP extraction; not an ADM/GLIDE default evaluation target |
| ADM / 1 | [bitmind/GenImage_ADM](https://huggingface.co/datasets/bitmind/GenImage_ADM) | `train-00000-of-00046.parquet` | `train` | Unseen synthetic target in default transfer evaluation |
| GLIDE / 1 | [bitmind/GenImage_glide](https://huggingface.co/datasets/bitmind/GenImage_glide) | `train-00000-of-00021.parquet` | `train` | Unseen synthetic target in default transfer evaluation |

Status: **VERIFIED-CODE** for the configured paths and roles; **VERIFIED-METADATA** for existence at the revisions recorded in the [source snapshot](audits/stage-a-source-metadata-2026-11-05.json). These upstream split names do not mean the project's train/validation/test partitions have been inherited from the upstream benchmark.

Additional CLIP extractor configurations are `midjourney` -> `GenImage_MidJourney/train-00000-of-00402.parquet` and `wukong` -> `GenImage_wukong/train-00000-of-00157.parquet`. Both mirrors are in the snapshot. They are absent from `fetch_data.py --pilot`; their actual use in recorded experiments is **UNVERIFIED**.

## 2. CNNDetection controls

| Input | Evidence / selection | Verification status |
|---|---|---|
| Cross-model archive | [`extract_crossmodel.py`](../scripts/extract_crossmodel.py) uses [sywang/CNNDetection](https://huggingface.co/datasets/sywang/CNNDetection), `CNN_synth_testset.zip`, selecting archive-order prefixes in `0_real` / `1_fake` directories | VERIFIED-CODE; current archive metadata recorded, bytes not downloaded |
| Default extractable folders | `biggan,gaugan,stargan,stylegan,stylegan2,imle,whichfaceisreal`; default cap 200 per binary class per folder | VERIFIED-CODE; cap is not a counted output |
| Five-generator experiments | `biggan,gaugan,stargan,stylegan,stylegan2`, default experiment cap 100 per binary class | VERIFIED-CODE; historical 1,000-image subset is DOCUMENTED-ONLY |
| ProGAN control | [`progan_experiment.py`](../scripts/progan_experiment.py) consumes `data/raw/CNNDetection/progan/<object class>/{0_real,1_fake}/*.png` | Local reader VERIFIED-CODE; exact acquisition command/archive member mapping UNVERIFIED |
| ProGAN historical size/format | Results section 10 states 20 object classes x (200 real + 200 fake), 8,000 images, 256x256 PNG | DOCUMENTED-ONLY; no local image inspection in Stage A |

The mirror currently advertises `progan_testset.zip` and `progan_val.zip`; their presence is **not evidence** of which archive populated the historical local ProGAN directory.

## 3. Provenance and licensing status

The [JSON source snapshot](audits/stage-a-source-metadata-2026-11-05.json) records eight mirror IDs, observed repository revisions, selected filenames, advertised sizes/LFS SHA-256 values, metadata URLs and per-source UTC retrieval times. The digests are **server-advertised**, not locally computed image/shard hashes. This is a current source inventory; it does not retroactively pin the bytes used by historical runs.

| Source family | Evidence checked on 2026-11-05 | License verification status / remaining work |
|---|---|---|
| GenImage mirrors | All six queried `bitmind/GenImage_*` API responses have no `cardData.license` value | Mirror license tag absent; missing tag does not mean unrestricted use. Mirror-to-original mapping/redistribution chain UNVERIFIED. |
| Original GenImage | [Upstream License](https://github.com/GenImage-Dataset/GenImage/blob/main/License) inspected: describes CC BY-NC-SA 4.0 with additional dataset terms and noncommercial use | Upstream license statement observed; applicability to each mirror item and underlying source-image rights UNVERIFIED. |
| ImageNet validation mirror | API response has no `cardData.license` value; [mirror card](https://huggingface.co/datasets/Tsomaros/Imagenet-1k_validation) identifies the source | Exact applicable ImageNet/source-image terms and mirror redistribution authorization UNVERIFIED. |
| CNNDetection | Mirror API tag `cc-by-nc-sa-4.0`; [upstream LICENSE.txt](https://github.com/peterwang512/CNNDetection/blob/master/LICENSE.txt) states CC BY-NC-SA 4.0 | Statements observed; original real-image/source restrictions and full provenance chain UNVERIFIED. |

No blanket licensing clearance is claimed. Do not distribute raw images based on this inventory. Attribution and applicable source terms still need source-specific confirmation before an artifact release.

## 4. Sampling, shards and preprocessing: initial inventory

- `fetch_data.py --pilot` downloads **shard 0 only** for five sources. URLs use mutable `resolve/main`; the downloader checks advertised byte length, not a cryptographic digest. Its docstring mentions `--url`, but the parser implements only `--pilot`.
- CLIP-layer and DINO extraction accept `--shard-index` and `--data-root`; the code replaces `00000` in configured filenames. This exposes additional shards but does not download or merge them.
- CLIP-layer configured caps: real 3,000, BigGAN 4,000, each listed target 3,000. DINO has the same caps for real/BigGAN/ADM/GLIDE. Actual usable row counts are **UNVERIFIED**.
- Reviewed canonicalization: RGB conversion -> square resize to 128x128 with Lanczos -> JPEG encode at quality 90 -> RGB decode -> model-specific image processor. Model processor/checkpoint revisions are not pinned in the reviewed constructors.
- Native spectra and degraded-image experiments are separate conditions, not interchangeable with the canonical clean cache. A precise per-run input/condition join remains **UNVERIFIED**.

## 5. Initial evaluation and leakage boundaries

- [`multiseed_eval.py`](../scripts/multiseed_eval.py) trains on real + BigGAN, validates on those sources, and evaluates seen BigGAN and unseen ADM/GLIDE. Per-source row permutations allocate approximately 50% / 15% / 35%, seeds 0-4 by default. This is fixed-source transfer, not a full GenImage LOGO sweep.
- ImageNet's upstream `validation` rows are reused as the project's real training/validation/test pool. No inference about upstream pretraining overlap follows from the split name.
- Real source identities, exact/perceptual duplicates across splits/shards, and cross-cache sample identity are **UNVERIFIED**. Distinct array indices are insufficient to establish unique source images.
- Historical results report JPEG/PNG, native-resolution, resampling and real-domain confounds. Those measured effects are **DOCUMENTED-ONLY** here, not fresh measurements.
- `docs/research-plan.md` calls for exact/perceptual deduplication and identity-based splitting. `audit_data.py` measures dimensions/format/statistics; it does **not** implement those identity checks in its reviewed path.

## 6. Current limitations and unfinished checks

1. Restore/locate the missing tracked `aidetect.data` implementation with the relevant owner before claiming clean-checkout reproduction.
2. Obtain approved existing data/cache inventories and exact historical acquisition/merge commands; no datasets/models were downloaded in this audit.
3. Link each result to input revision/digest, sample IDs and counts, preprocessing condition, seed/split, code/environment revision and output hash.
4. Confirm license/attribution scope separately for each mirror and original source.
5. In Stage B (only after authorization), settle LOGO/source/condition/split contracts and cache row identities with JT/LJ/BK as appropriate.
6. In Stage C, run source-level duplicate/leakage controls on approved inputs. In Stage E, reconcile all 19 historical verification records with their actual artifacts and applicability.

The historical [`verification.md`](verification.md) is preserved. It needs scoped follow-up evidence; its old PASS statements are not evidence that this clean checkout passes today. Stage A does not change model-freezing decisions, inference CLI, ablations or paper/presentation artifacts.

## 7. Code-to-claim audit and identity requirements

The [Stage A code audit](audits/stage-a-code-audit-2026-11-05.md) provides baseline-pinned code references and the detailed verification follow-up inventory.

| Question | Current finding / evidence status |
|---|---|
| Is LOGO implemented anywhere? | VERIFIED-CODE in `crossmodel_experiment.py`: five fake-generator holdouts with a fixed shared real pool; it is a different protocol from excluding a generator's paired real domain. GenImage default evaluation is fixed BigGAN transfer. |
| Are cache rows proven aligned? | UNVERIFIED. Fusion truncates to minimum source lengths and joins by index; CLIP/DINO caches do not persist stable sample identity in the reviewed writes. |
| Are real images proven disjoint? | UNVERIFIED by source identity. Verification asserts index disjointness, not exact/perceptual image deduplication across partitions/shards. |
| Are labels/class distributions proven correct? | Binary source labels are configured in code. Semantic class mappings, actual counts, corrupt-image skips and class coverage require the missing adapter and real inputs. |
| Are conditions interchangeable? | No such evidence. Degradation uses projected CLIP global features; the README's final detector uses L10 CLS. Raw/bilinear/Lanczos/flip/degradation caches need separate condition keys. |
| Do all documents describe the same shard population? | UNVERIFIED. Verification's one-shard scope, summary JSON's two-shard note and README's three-shard claims require per-result lineage. |

A future approved per-sample manifest should bind `dataset_id`, immutable dataset revision, shard/archive member, row/source-image ID, local raw SHA-256, binary label and its rule, semantic class/domain, generator, parent identity for variants, processing condition, split/seed/fold and feature-cache row. These fields are requirements for follow-up, **not a claim that such a sample manifest exists today**. Actual row inventory and source-level leakage testing remain outstanding.

## 8. Current validation evidence and handoff

See the [Stage A report](audits/stage-a-report-2026-11-05.md) and [exact bounded-validation commands/results](audits/stage-a-validation-2026-11-05.json).

Actual attempts to run `check_env.py`, `audit_data.py` and `verify_pipeline.py` exited 1 on missing dependencies. A direct adapter import independently failed with `No module named 'aidetect.data'`. `data/raw` and the four inspected feature caches are absent. **None of the full pipeline's 19 checks ran.**

Available checks passed at their limited scope: all 43 tracked Python files parse; five configured pilot paths agree with audit configuration and fetched metadata; the existing rank-AUC function agrees with a pairwise reference on three synthetic cases; three existing canonicalizers agree on one synthetic image. These do not establish real-image deduplication, cache alignment, historical metrics or full experiment reproducibility.

Stage A status is **PARTIAL** due to the explicit evidence/reproduction gaps. [Draft PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5) is the review surface. Stage B-E remain pending the user's independent review and authorization.

## 9. Review closure addendum — 2026-11-05

The user reported completion of an independent GPT-6 review and conditionally authorized Stage B. At closure inspection PR #5 still had its original three commits and no GitHub review submissions or comments. This is a user-reported independent review, not a teammate GitHub approval.

The missing-adapter finding above applies to **main at the stated baseline**. A trustworthy original implementation is now visible in JT's unmerged [PR #4](https://github.com/Exile-Zhang-T/ai-image-detection/pull/4): [parquet_source.py at c252df6](https://github.com/Exile-Zhang-T/ai-image-detection/blob/c252df621956f0d226cc96714d8b0de2aaf06b67/src/aidetect/data/parquet_source.py). The baseline's unanchored `data/` ignore rule matches `src/aidetect/data/`; JT's packaging change anchors it to `/data/`. The module iterates physical shard rows and exposes `Sample.index`, while skipping image-opening exceptions; downstream historical cache writes still do not retain that index. This code was inspected, not executed or copied into this branch. Historical cache order/bytes remain UNVERIFIED.

JT's [proposed model freeze](https://github.com/Exile-Zhang-T/ai-image-detection/blob/c252df621956f0d226cc96714d8b0de2aaf06b67/docs/MODEL_FREEZE.md) describes a **different** system: 768-d CLIP L10 CLS plus native-image DINO patch **mean**, independent probes and 50:50 late fusion, evaluated on a WildFake 70/15/15 in-distribution split. It must not be conflated with the baseline README's GenImage patch-std concatenation or with LOGO. These are inspected branch declarations/code, not currently reproduced metrics or an agent decision to change the model.

The Stage A documents are ready for teammate review; **full experimental reproduction remains BLOCKED** on the current main checkout. Stage B proceeds separately from latest main under the user's new authorization. Earlier audit results and timestamps remain historical snapshots.


## 10. Post-merge review — 2026-11-17

Main at `4ac8f15` now includes JT's tracked Parquet adapter and frozen WildFake model, plus LJ's inference CLI. The adapter imports in the current isolated validation environment. [The post-merge Stage A report](audits/stage-a-report-2026-11-05.md#11-post-merge-review--2026-11-17) records JT's current WildFake alignment evidence, exact scope of the passing checks and the remaining asset blockers. The entries above record November 5 observations. Historical GenImage run and cache provenance remain UNVERIFIED.
