# Evaluation Protocol and Split Governance

Owner: Jiacheng Bao (JC). Audit date: 2026-11-05, Asia/Shanghai. Status: **proposed governance contract; owner confirmation pending**.

Baseline **M**: [`35774bdf002a4e4a98d7392841548debefd35862`](https://github.com/Exile-Zhang-T/ai-image-detection/tree/35774bdf002a4e4a98d7392841548debefd35862). Inspected proposal **J**: JT [PR #4](https://github.com/Exile-Zhang-T/ai-image-detection/pull/4), fixed at [`c252df621956f0d226cc96714d8b0de2aaf06b67`](https://github.com/Exile-Zhang-T/ai-image-detection/tree/c252df621956f0d226cc96714d8b0de2aaf06b67). J is **unmerged** at audit time. No reviewed implementation is changed here.

Stage A dependency: [PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5), head `2c47814b571cf40ddaeeb94075aec8d6514d5c18`, Ready for Review; BK `hpyunq` and LJ `lijz0128` requested. Stage B branch `member/jc/evaluation-protocol` starts at M and contains no Stage A commits. Stage A evidence is referenced, not assumed merged.

## Evidence levels

- **CODE:** observed in a fixed tracked implementation; not proof it ran on the historical inputs.
- **HISTORICAL:** a tracked result/document reports it; metric not recomputed here.
- **CURRENT-INPUT:** a named current input was actually checked, with method/scope in validation evidence. Structural checks cannot be promoted to accuracy/leakage reproduction.
- **UNVERIFIED:** missing input, mapping, run record or owner decision.
- **PROPOSED:** required future behavior, not a claim of implementation or team approval.

## 1. Protocol matrix: populations and partitions

| ID | Protocol | Train / validation | Test and isolation | Seed / split / fold | Current implementation / status |
|---|---|---|---|---|---|
| G-FIX | Fixed-source BigGAN -> ADM/GLIDE | ImageNet-mirror real and BigGAN; independently permuted; per source train `[:n//2]`, validation `[n//2:int(.65*n)]` | Seen: remaining real+BigGAN. Unseen: the same real test rows + all available ADM or GLIDE rows. No target fakes in fit/selection | NumPy RandomState seeds 0-4 by default; approximately 50/15/35; target is a test condition, not a LOGO training fold | M [`scripts/multiseed_eval.py`](../scripts/multiseed_eval.py); CODE. Array indices disjoint by construction; parent-image disjointness UNVERIFIED |
| C-LOGO | CNNDetection fake-generator LOGO, shared real pool | Pool reals from all five generator folders; fixed real train/validation; nonheld fake generators use 80/20 archive-output prefixes | Held fake generator + fixed real test pool. Held generator's associated real domain is represented in the pooled real training population | Seed 0; real 60/15/25; five folds: biggan/gaugan/stargan/stylegan/stylegan2; default cap 100 per binary class/folder | M [`scripts/crossmodel_experiment.py`](../scripts/crossmodel_experiment.py); CODE. This is not paired real-domain holdout |
| C-PAIR | Paired real-domain holdout | Exclude both fake generator g and its paired real domain d(g) from training **and** selection | Held fake g + unseen paired real d(g), with source identity separation | Fold = explicit `(g,d(g))`; seed/split must be declared. No run contract verified | Historical section 11 discusses simultaneous fake/real domain shift. No exact implementing path or detailed output establishing this protocol found in reviewed M. **UNVERIFIED**, not implemented by C-LOGO |
| P-CLASS | Class/content holdout, ProGAN | Remaining 15 alphabetic object classes, shuffled seed 0; 80/20 train/validation | Last five alphabetic classes, all observed rows; generator remains ProGAN | Held class list derived from actual directories; historical list pottedplant/sheep/sofa/train/tvmonitor is HISTORICAL until inputs inspected | M [`scripts/progan_experiment.py`](../scripts/progan_experiment.py); CODE. Separate random 60/15/25 run is a comparator, not the class holdout |
| W-SEEN | WildFake frozen in-distribution held-out split | J `src/aidetect/freeze.py`: split each group x condition cell, train/validation; all generators and real sources participate | Same generator/source universe in test. Parent identity separation still UNVERIFIED | Freeze seed 0; nominal 70/15/15 with cell rounding, recorded 20,984/4,508/4,508 rows. Do not substitute ideal 21,000/4,500/4,500 | J `docs/MODEL_FREEZE.md`, `src/aidetect/freeze.py`, bundle report; CODE + HISTORICAL. **Not LOGO** |
| W-LOGO | WildFake fake-generator LOGO, shared real sources | J `research/wildfake/scripts/eval_wildfake.py`: cell-stratified base split; remove held fake group from train/validation; retain real groups | Base test real rows + held fake group test rows. Held fake base train/validation rows are excluded, not added to test | LOGO branch uses seed **0**, even if `--seeds` changes seen runs; 26 fake groups in result metadata. Cell 70/15/15 | J evaluator plus `research/wildfake/results/wildfake_logo.json`; CODE + HISTORICAL |

All label counts and domain names above are configured or historically recorded, not newly counted images. Storage shard is not evaluation fold. Random-seed replication is not independent data-shard replication. Shared real rows induce dependence across target/fold scores; paired/clustered inference needs an explicit resampling unit.

Within-generator CNNDetection (`scripts/crossmodel_within.py`, M) independently splits real and fake rows 60/15/25, seed 0, within each folder's domain. It is neither a domain holdout nor cross-generator transfer. ProGAN's random path permutes all rows without explicit class/label stratification despite its comment.

## 2. Selection, calibration and permitted target information

| Protocol | Hyperparameters / transforms | Threshold and calibration | Target access rule and claim limit |
|---|---|---|---|
| G-FIX | StandardScaler fit on train; C in {0.001,0.01,0.1,1} chosen on seen validation AUROC | Main multiseed evaluator reports ranking AUROC only; no threshold selected there. Separate paired-system paths fix C=0.1 and must be identified separately | No ADM/GLIDE labels, means, source matching, PCA fit or metrics may select the zero-shot detector. Test labels permitted only for post-freeze scoring |
| C-LOGO | Train-fitted scaler; C in {0.0001,0.001,0.01,0.1,1} on nonheld fake + shared-real validation | AUROC only in reviewed path; no operating threshold/calibration | Shared real-source access is part of the declared protocol. Held fake rows cannot guide selection. Do not describe real-domain generalization |
| C-PAIR | PROPOSED: fit transforms/C on nonheld generators and nonheld real domains only | PROPOSED: select threshold/calibration on a disjoint allowed validation set; no test-domain fitting | Pairing map must be specified independently of held target outcomes. Both domains excluded from fit/selection. Simultaneous domain+generator shift cannot isolate a causal generator effect |
| P-CLASS | Scaler and C grid selected on the remaining-class validation partition | AUROC-only reviewed path; deployment threshold not established | Held classes excluded from fit/selection. Post-freeze evaluation labels allowed. No unseen-generator claim |
| W-SEEN | Two independent train-fitted probes; C grid {0.001,0.01,0.1,1} selected on validation; recorded selected C 0.01/1.0 | Frozen fusion threshold = 99th percentile of validation-real scores; decision `score > threshold`; score uncalibrated | This is in-distribution evaluation. Freeze changes, threshold changes and calibration are JT decisions. Test AUROC must not be relabeled cross-generator |
| W-LOGO | Train-fitted scaler/C on fold's nonheld generator validation | Evaluator selects threshold from fold validation-real predictions; test-ROC TPR@FPR is a descriptive metric, not a deployed threshold guarantee | Fake target excluded from fitting/C/threshold choice. Real universe remains shared. Separate source-matched/condition analyses need separate labels |

**Target-calibrated modifier G-FIX-CAL:** M [`scripts/recalibration_eval.py`](../scripts/recalibration_eval.py) reserves 30% of target fake rows and the first third of held real rows for temperature/isotonic fitting or a real-calibration quantile threshold. It evaluates on the remaining target fake/real rows (seed 0). This uses labeled target data; it is an adaptation experiment, **not zero-shot G-FIX**. It fixes probe C=0.1; calibration set differs from the original seen validation partition. Historical ECE/accuracy claims require this qualifier. `scripts/calibration_eval.py` measures uncalibrated shifted scores and does not fit a calibrator.

**Target-informed diagnostic W-MATCH-COND:** J `eval_wildfake_full_logo_condition.py` chooses nearest real source using base seed-0 training features **including the later held fake group**, then excludes one condition and the fake generator from fitting. Selection is informed by target-generator features even though the classifier excludes them. Treat as a declared content/condition diagnostic, not strict target-blind LOGO or C-PAIR. This is a static observation, not proof of numerical bias or a rerun.

## 3. Source / split / condition contract (PROPOSED)

| Concept | Required meaning and record |
|---|---|
| Dataset identity | Dataset ID + immutable revision + source terms/provenance record. Cache checksum alone does not identify source rows |
| Binary label | Governance convention `0=real`, `1=AI`. Keep raw source label and conversion rule. WildFake research caches use the reverse convention (`0=fake`, `1=real`); freeze/evaluator explicitly invert it |
| Generator / real domain | Separate `generator` for synthetic rows and `real_domain` for real rows. WildFake `group` encodes either; `family` is documented as a processing-transform family, not necessarily architecture family |
| Shard / row | Immutable shard/archive member + physical source row ID, before decoder skips. JT's proposed adapter exposes physical `Sample.index`; extraction cache row is a separate coordinate |
| Parent identity | Stable identity for the original underlying image, independent of JPEG/blur/flip variants. Keep raw byte hash per variant and the parent linkage evidence. Similarity clustering must be versioned separately |
| Dataset condition | Original variant/collection processing, not model preprocessing or generator identity. Preserve parent linkage across conditions |
| Preprocessing profile | Branch-specific model input transform, RGB/resize kernel/JPEG settings, processor/model revisions and software environment. CLIP canonical and DINO native may deliberately differ |
| Split definition | Named algorithm + revision + input population digest + exact membership IDs. A ratio is insufficient. Group **all same-parent variants** into one partition within a protocol/seed/fold; do not confuse generator-stratification with image-group splitting |
| Seed / fold | RNG implementation and seed; protocol-specific held generator/domain/class list. Save split membership; scripts use different seed loops, so never infer seeds from a handoff-wide summary |
| Selection ledger | Exact train, hyperparameter-validation, calibration and test memberships; transform fit populations, C grid, chosen threshold/calibrator and selection rule |
| Result identity | Code/config revision, dataset/cache digests, representation/preprocessing, protocol/seed/fold, realized counts, metric definition and output hash |

Implementation status: existing index splits are observed CODE; parent-group isolation and complete identity sidecars are PROPOSED. A historical cache cannot be upgraded to identity-verified by assigning new IDs to unknown row order. Parent-group splitting may change class balance and sample counts; owner review is needed before new experiments.

### Population-level shard_scope — post-merge correction, 2026-11-23

`shard_scope` names the source population from which feature rows and evaluation
partitions are selected. Record it independently of the physical row-level
`shard`, `protocol_id`, seed/fold, split membership, dataset `condition`,
model preprocessing and `feature_row_index`. One population can support several
protocols and seed/fold assignments, each with its own selection ledger.

| Population family | Illustrative shard_scope identifier | Evidence to retain |
|---|---|---|
| GenImage shard 0 | `example/genimage-shard-0` | Dataset IDs and immutable revisions, exact shard-0 files per source, selection rules and available member ledger |
| GenImage pooled three-shard | `example/genimage-pooled-3shard` | Dataset IDs and immutable revisions, all three component shard files per source, pooling/selection rules and available member ledger |
| Named WildFake handoff | `example/wildfake-frozen-30k-handoff` | Exact handoff version and artifact references, underlying source/component inventory and available member ledger |

These identifiers are examples only. They assign no historical population identity.
The frozen WildFake 30k name is a recorded handoff designation; the name alone
provides no independently counted population or sample mapping.

A producer's companion population record should bind the chosen identifier to
the dataset/source versions, component shard or archive-member inventory and
immutable revision evidence. Retain locally verified artifact hashes, exact
physical source-row or member identities, selection/pooling and decode-skip rules,
and a versioned membership ledger with its digest where that evidence exists.
Keep protocol-specific split membership, seeds/folds and conditions separately
recorded. Distinguish source-advertised metadata from locally verified bytes.

For unavailable historical membership, hashes or producer records, explicitly
record `UNVERIFIED` in the human inventory and leave unsupported values absent.
Do not reconstruct unknown row mappings from feature positions. A producer may
add the optional declaration to a v1 sidecar under the
[compatibility rules](cache-identity-contract.md#optional-population-declaration--2026-11-23);
the current auditor does not enforce it.

## 4. Result-to-claim boundaries

| Claim / record | Required scope label | Current evidence |
|---|---|---|
| M README pooled ADM .850 / GLIDE .851 and fusion .877/.866 | GenImage, canonical clean, claimed three-shard pooled, fixed BigGAN transfer | HISTORICAL; summary JSON note instead says two shards for layers/PCA/fusion; exact detailed inputs missing |
| M results section 17 | Shard-0 vs shard-1 vs two-shard results as stated per table | HISTORICAL; not a reproduction of README three-shard final result |
| M verification 19/19, shuffle .494, real-vs-real .481 | Named single-shard caches and narrow original controls | HISTORICAL; not parent-image deduplication or pooled cache certification |
| CNNDetection section 11 .407 | Claimed paired generator/domain shift | HISTORICAL mapping unresolved; reviewed C-LOGO shares all real domains and cannot establish that mapping |
| ProGAN held-class .924 | Single-generator content holdout, historical 8,000 images | HISTORICAL; actual directory/sample manifest absent |
| J freeze AUROC .9761 | WildFake W-SEEN, CLIP L10 + DINO **mean**, late fusion, seed 0 | Tracked report + implementation, not current metric reproduction |
| J WildFake LOGO and external validation files | Their own cache, representation, test-domain access and seed scope | Separate from the frozen W-SEEN bundle; presence of JSON does not imply evaluation of the exact deployment detector |

Detailed representation and result evidence will be maintained in `docs/result-provenance.md` in this Stage B PR. No numerical result is frozen or modified by JC in this document.

## 5. Decisions and Stage C prerequisites

- **JT:** confirm proposed PR4 adapter/freeze provenance, branch dimensions and mean-vs-std scope; confirm cache index semantics and original split membership. No freeze override is authorized.
- **LJ:** review the source row/skip/identity and CLI input boundaries; confirm original adapter applicability to historical caches.
- **BK:** confirm which protocol/data/representation applies to each ablation cell; shared source/seed labels alone do not establish comparability. No ablation changes here.
- **YR:** confirm per-table primary artifacts and the distinction between historical GenImage, WildFake W-SEEN, LOGO and target-adapted results. GitHub identity remains UNVERIFIED; no username guessed.
- **Stage C gate:** explicit authorization; approved input access/licensing, immutable cache/shard hashes, complete row/parent/condition mapping, reviewed protocol and selection ledger, isolated dependency environment, and owner-approved production integration. Until then real-image leakage/negative controls remain unrun.
