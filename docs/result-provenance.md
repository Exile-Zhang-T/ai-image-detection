# Representation and Result Provenance

Owner: JC. Date: 2026-11-05. Status: **PARTIAL; owner confirmation and metric reproduction pending**. Scope and evidence vocabulary are defined in [evaluation-protocol.md](evaluation-protocol.md); the executable metadata boundary is in [cache-identity-contract.md](cache-identity-contract.md).

M = main `35774bdf002a4e4a98d7392841548debefd35862`. J = inspected JT PR4 proposal `c252df621956f0d226cc96714d8b0de2aaf06b67`. All J paths below are references to that **unmerged immutable tree**, not local main files or production changes. [J source tree](https://github.com/Exile-Zhang-T/ai-image-detection/tree/c252df621956f0d226cc96714d8b0de2aaf06b67).

## 1. Representation matrix

| Representation | Dimension and evidence | Extraction / input path | Applicable result population and limits |
|---|---|---|---|
| CLIP ViT-B/32 Layer-10 CLS | **768**, the vision hidden width; official pinned configuration + J probe arrays structurally checked | M `extract_clip_layers.py`: `hidden_states[10][:,0]`; RGB -> Lanczos 128 -> JPEG90 -> CLIP processor. J model runner uses the same expression and CLIP canonicalizer | GenImage layer caches and J WildFake CLIP branch have this representation but different datasets/splits. Historical actual cache shapes/bytes unavailable |
| CLIP projected global | **512**, projection dimension in official configuration | M `src/aidetect/features/clip.py`: `image_embeds`; model processor follows caller's preprocessing | M pilot/global results and `degradation_eval.py` use this path. It is not L10 CLS |
| DINOv2-small patch std | **384**, per-channel std retains model hidden width | M extractor uses `last_hidden_state[:,1:].std`; M caller canonical128/JPEG90; J WildFake base notebook also canonicalizes before std | Historical GenImage concatenation and WildFake std baseline. Not the J frozen mean-token branch |
| DINOv2-small patch mean | **384**, per-channel mean; J probe arrays structurally checked | J `src/aidetect/model_runner.py` uses native RGB -> AutoImageProcessor -> `last_hidden_state[:,1:].mean(dim=1)` | J WildFake frozen late-fusion model. Native vs canonical mean experiments must retain their own preprocessing labels |
| GenImage L10 + DINO std concatenation | **1152 expected from 768+384**, not README's implied 896 | M `fusion_pair.py` / `paired_systems.py`, positional feature concatenation | Code/config-derived expected width, not a measurement of unavailable GenImage caches. Do not rewrite JT/BK artifacts without owner confirmation |
| J frozen two-probe late fusion | Two independent **768** and **384** inputs -> one scalar score; not a single concatenated probe | `src/aidetect/freeze.py`, `model_runner.py`, `inference.py`; 0.5 times each branch's AI-class probability | `wildfake-clipdino-mean-latefusion-v1`, W-SEEN. No agent change to this freeze |
| M degradation fusion | **896 expected from 512+384** | `degradation_eval.py` calls projected global CLIP + DINO std, not layer extractor | Historical 800/source shard-0 degradation experiment. Its result cannot be assigned to L10 final deployment without separate evidence |

Official configuration observations (small JSON only, no weight download): [CLIP config at 3d74acf](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/config.json), [DINO config at ed25f3a](https://huggingface.co/facebook/dinov2-small/blob/ed25f3a31f01632728cabb09d1542f84ab7b0056/config.json). Exact contents, preprocessing configs, digests and retrieval times are in the [validation record](audits/stage-b-validation-2026-11-05.json). These current revisions do **not** retroactively establish which backbone/processor revisions historical runs loaded. Canonical image size is distinct from the processor's final tensor/crop size.

## 2. Current input checks versus historical metrics

J's tracked inference bundle is **29,748 bytes** of scaler/probe parameters, not backbone weights. Reading the Git blob with NumPy `allow_pickle=False` confirmed:

- SHA-256 `2cfa3e8d43973894c98db27b1361f2d4292b626b33f4ab4cd5164a4b40272a86`, equal to J's recorded report digest.
- CLIP mean/scale/coefficient arrays have length 768; DINO counterparts length 384.
- Bundle threshold equals the report value `0.8605600703803945`.
- Reported partition counts sum to 30,000. This is report arithmetic, not an independent sample count.

These are **CURRENT-INPUT structural checks of a fixed tracked bundle/report**. Training, real-image inference, cache feature extraction, parent-image split safety, AUROC and calibration have **not** been rerun. The bound parameters cannot establish the original cache row identity or split safety by themselves.

## 3. Result evidence matrix

| ID / claim | Artifact and expected producing path | Dataset / split / representation | CODE / HISTORICAL | CURRENT-INPUT revalidation | UNVERIFIED / permitted wording |
|---|---|---|---|---|---|
| R1 GenImage pooled CLIP .850 ADM / .851 GLIDE; fusion .877/.866 | M README; `experiments/summary_metrics.json` fusion; producer family `multiseed_eval.py` / `fusion_pair.py` | Claimed three-shard G-FIX; L10/std concat | Code paths and rounded historical values exist | JSON parsing only; not metrics | Summary `_note` says layers/PCA/fusion two-shard. Missing detailed outputs/cache pooling receipt prevents a unified shard attribution |
| R2 layer/PCA ordering | M results sections 13-17, summary `layers`/`pca`; `pca_sweep.py` and paired scripts | Single-shard and two-shard runs coexist | Historical values and revised conclusions | No numerical recomputation | Do not present a unique L10/PCA64 optimum across shards; bind each table to exact original input and ordering |
| R3 shard replication | M summary `replication` includes 0/1/2/Pooled; results section 17 principally discusses shard0/shard1/combined2 | Storage-shard replication, not seed replication | Historical tables disagree in coverage/version | JSON metadata inspection | Pooled AUROC is not the mean of per-shard AUROCs; population/fit/test receipts required |
| R4 CNNDetection .913 within vs .407 leave-out | M results section 11; `crossmodel_within.py` and `crossmodel_experiment.py` | Within-domain vs claimed paired generator/domain shift | Within-generator code is clear; shared-real LOGO code also exists | No image or score rerun | Exact .407 producer/run mapping unverified. Current shared-real script is not C-PAIR |
| R5 ProGAN class holdout .924 | M results section 10; `progan_experiment.py` | One generator, 20 object classes; historical 8,000 inputs | Script + historical value | No sample/metric rerun | Supports only stated content holdout once input membership is confirmed |
| R6 old 19/19 and negative controls | M `docs/verification.md` / `verify_pipeline.py` | Named single-shard caches; index/control/invariance checks | Historical records; narrow checks implemented | Full pipeline attempt exits on missing sklearn | Not parent identity verification and not a certificate for pooled or WildFake caches |
| R7 target recalibration ECE .02-.03 | M README and `recalibration_eval.py`; default `experiments/recalibration.json` untracked/absent | G-FIX-CAL, labeled target calibration + disjoint remaining test | Implemented selection path; historical claim | No calibration rerun | Say target-calibrated/adapted, not zero-shot performance |
| R8 J freeze AUROC .9760568575 | J `artifacts/models/clipdino_mean_latefusion_v1.json`; `scripts/export_frozen_model.py` -> `freeze.py` | WildFake 30k W-SEEN, seed0, CLIP L10 + native DINO mean, late fusion | Full tracked report and code; historical metric | Bundle digest/dimensions/threshold + report arithmetic checked | AUROC/TPR remain HISTORICAL. Not LOGO or external generalization |
| R9 J 26-generator LOGO macro .9346425817 | J `research/wildfake/results/wildfake_logo.json`; compatible evaluator `eval_wildfake.py --protocol logo` | 30k base cache, CLIP L10 + canonical DINO std concatenation, fold seed0 | Tracked result says `seeds:1`; compatible code masks held fake groups | Parsed metadata, not score recomputation | Actual invocation and cache input identity not independently verified. Different system from R8 |
| R10 J corrected multiseed all-real/matched-real | J `wildfake_patch_full_multiseed_corrected.json`; `eval_wildfake_patch_full_multiseed.py` | Declared 30k, 5 seeds; matched-real test slices | Script's variable named `clip` actually concatenates CLIP l10 and DINO std; source map uses base training features including later target fake group | JSON metadata only | Matched-real diagnostic is target-informed. The variable name alone cannot support a CLIP-only paper label |
| R11 J native vs canonical mean | J `wildfake_native_vs_canon_mean.json`; `eval_wildfake_native_vs_canon_mean.py` | Result records 5 seeds; distinct DINO input conditions | Tracked code/result | Metadata only | No feature equality or actual native/canonical cache contents checked |
| R12 J WildFake -> GenImage | J `wildfake_to_genimage_full.json`; `eval_wildfake_to_genimage_full.py` names that default output | Result says all-generator WildFake training, GenImage two 3,000-row real shards, 6,000 per source, 3 seeds | Historical protocol metadata and matching output path | Metadata only | Not R1's BigGAN-only training or three-shard pooled study. The script truncates L10 to DINO length and assumes ordering; exact invocation/cache identity still needs owner receipt |

An "expected producing path" is a code/result compatibility link, **not proof of the exact historical invocation**. A tracked JSON is stronger than prose for traceability but remains historical until raw inputs, code/config and scores reproduce it. Output hashes locate files; they do not prove measurement correctness.

R12's declared 6,000 is per source/key, not the total real+fake binary test size. Its code tests evenness of `n_real`, not exact equality to 6,000; neither the comment nor the reported value supplies independently counted samples.

### Population metadata addendum — 2026-11-23

For subsequent result inventories, record `shard_scope` as a separate key or
column alongside dataset/revision, protocol, seed/fold, split and condition.
Use the [population contract](evaluation-protocol.md#population-level-shard_scope--post-merge-correction-2026-11-23)
to distinguish GenImage shard-0, pooled-three-shard and named WildFake populations.
The preceding matrix remains the original November 5 evidence snapshot.
Its population descriptions are documented claims until the matching producer
records and membership are available. The optional v1 declaration supplies no
new historical identity, metric reproduction or actual cache-byte evidence.

## 4. Source/index and model-description decisions still open

1. **Main adapter gap:** the trustworthy original adapter exists in J, introduced by JT's packaging change `266af9d8c84afda47247a6702989a0dc7480ef3b`; main still lacks it. Do not implement a guessed substitute. Confirm historical adapter revision and skipped-row behavior with JT/LJ.
2. **J common-coordinate risk:** `freeze.py` verifies DINO metadata against `clip[index]`, but splits full CLIP group/condition coordinates and then accesses `clip[train]` and `dino[train]`. For nonidentity/subset indices, that is not an explicit aligned join. Whether the real corrected cache has identity indices is UNVERIFIED; ask JT before relying on it or changing production code.
3. **Real-domain claims:** J evaluator's `lorso` branch excludes the held real group using `groups != heldout` in both fitting and test masks. Inspection therefore does not establish evaluation on that held real domain. Keep any leave-real-source-out claim unconfirmed pending JT's actual run/path clarification. No numeric consequence is asserted.
4. **Counts and versions:** J result tree contains 115 JSON files at the pinned revision, matching its manifest count, while handoff prose says 114. Resolve the snapshot version label; do not silently normalize counts.
5. **No rights inference:** feature hashes, readable mirrors or a private cache distribution link do not establish licensing/parent mapping. Source access/terms and sample lineage remain prerequisites.

## 5. Owner confirmation ledger / Stage C gate

| Owner | Needed confirmation | Current state |
|---|---|---|
| JT (`Exile-Zhang-T`, PR4) | Frozen representation/protocol, historical script invocation, source/cache revisions, index identity, target-informed matching and held-real test scope | Requested in PR discussion; not resolved by this audit |
| LJ (`lijz0128`, issue1/PR4 log) | Adapter applicability, physical source rows, cache producer sidecars and reviewed integration boundary | PR5 review requested; no acceptance claimed |
| BK (`hpyunq`, PR3/issue2) | Per-cell source/shard/split/representation and compatible paired samples; dimensional labels need review | PR5 review requested; no ablation edited |
| YR (GitHub identity unverified) | Primary table artifact, historical-vs-frozen system labels and shard scope | No guessed reviewer account or paper edit |

Stage C requires explicit authorization and approved real inputs, locally verified hashes/shapes/full population, trustworthy row/parent identity maps, agreed protocol and selection ledger, isolated dependency environment, and owner-approved production changes. The sidecar auditor and 20 synthetic tests prepare that work; they do not execute it.
