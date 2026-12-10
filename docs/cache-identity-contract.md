# Cache Identity and Alignment Contract

Owner: JC. Status: **proposed**, executable sidecar checker included; production integration requires JT/LJ confirmation. See [protocol governance](evaluation-protocol.md). The tool checks declared metadata only and does not read NPZs, images or model weights.

## 1. Two identities and two kinds of condition

The source key is `(dataset_id, dataset_revision, shard, source_row_id, condition)`. `source_row_id` is a physical source row/member identity before decode filtering, not an extraction array position. Different immutable revisions are different source keys even when lengths match.

`parent_image_id` identifies the underlying original image across JPEG/blur/noise/flip variants and source copies. Version 1 uses `sha256:<64 lowercase hex>` for an independently established original-parent byte digest. If original bytes or parent linkage are unknown, write UNVERIFIED in the human inventory and do **not** fabricate an auditor-valid digest. Byte hashes alone cannot discover perceptually identical re-encodings; Stage C needs an independently versioned similarity/parent mapping.

`condition` describes the dataset's input variant and binds the source key; `raw_sha256` hashes that variant's original input bytes. `preprocessing_id` belongs to a feature block, so CLIP canonical128/JPEG90 and DINO native preprocessing may differ while joining the same input. A clean/blurred dataset row mismatch is rejected; an intentional branch preprocessing difference is allowed. The checker does not approve the scientific validity of that difference.

## 2. JSON sidecar version 1

Each sidecar describes **one feature array**, one protocol, seed and fold assignment, with every row in feature-array order. Separate assignments are needed for other seeds/folds even if the underlying feature bytes are reused. `tests/test_cache_identity.py::sidecar` is a complete synthetic example, not historical evidence.

| Scope / field | Type / rule | Evidence required from producer |
|---|---|---|
| `schema_version` | integer 1; booleans rejected | Version of this sidecar contract |
| `cache_id`, `feature_key` | nonempty strings | Named artifact and actual NPZ key |
| `cache_sha256` | 64 lowercase hexadecimal characters | Locally computed hash of the immutable feature-cache file |
| `feature_rows` | positive integer, equals sidecar row count | Actual array row count read by an approved ingestion step; checker only verifies the declaration |
| `model_id`, `model_revision` | ID string; immutable 40/64 hex revision | Backbone and processor revisions/configuration in extraction receipt |
| `preprocessing_id` | nonempty profile identifier | Versioned transform/environment record; a filename is insufficient |
| `protocol_id` | nonempty identifier; same across joined blocks | Approved protocol plus exact split-membership receipt |
| `rows` | nonempty JSON list | Complete row ledger, not a prefix/sample |
| row `dataset_id`, `dataset_revision` | ID string; immutable 40/64 hex | Dataset revision and source provenance/permission record |
| row `shard`, `source_row_id` | nonempty strings | Exact immutable shard/archive member and physical row/member identifier |
| row `parent_image_id`, `raw_sha256` | parent `sha256:` digest; variant 64-hex digest | Verified linkage from parent image to source variant and input bytes |
| row `condition`, `source` | nonempty strings | Dataset processing condition; fake generator or real domain |
| row `label` | integer 0=real, 1=AI; booleans rejected | Explicit conversion from raw dataset convention; keep conversion record outside sidecar |
| row `split` | train / validation / calibration / test | Exact role under declared protocol; not upstream dataset split name |
| row `seed`, `fold` | nonnegative integer seed; nonempty fold string | RNG/split implementation and held generator/domain/class receipt |
| row `feature_row_index` | integer matching list position, 0..N-1 | Exact array coordinate; no gaps, duplicates or silent renumbering during audit |

All required string identifiers must be nonblank with no surrounding whitespace. Additional producer provenance may be retained, but the checker does not validate unknown fields. The schema cannot by itself prove a reported digest, row count, revision, split membership or parent mapping is true.

### Optional population declaration — 2026-11-23

Existing `schema_version: 1` sidecars may add a top-level `shard_scope` string
that refers to the producer's
[population record](evaluation-protocol.md#population-level-shard_scope--post-merge-correction-2026-11-23).
This additive declaration is optional for v1, including previously created
sidecars. The schema version and existing required fields remain as defined above.
Physical `rows[].shard` identifies each source component; `shard_scope`
identifies the intended population independently of protocol, seed/fold, split,
condition and array coordinates.

The current auditor validates existing v1 declared identities, row order, row
metadata and protocol agreement. It treats `shard_scope` as unknown producer
metadata and does not enforce its presence, equality across sidecars, type or
correctness. Sidecars with different declarations can therefore pass if all
existing v1 checks pass. It does not authenticate the declared population, verify
the underlying cache bytes or prove complete membership or parent-image isolation.
Both results retain `scope=declared_metadata_only` and
`feature_bytes_verified=false`.

A future enforceable producer/auditor contract for population declarations
requires separate owner approval and regression coverage. This documentation
adds no auditor implementation or real-cache validation.

## 3. Join and rejection rules

1. Validate both nonempty ledgers and declared feature-row counts. Fail on missing fields, malformed types, mutable `main` revisions, or invalid hashes. One sidecar cannot mix seed/fold assignments.
2. Reject duplicate source keys, even if feature row indices are distinct. Within either sidecar, variants with the same parent/seed/fold must share split, label and source.
3. Require identical input key **sets** across blocks. Missing middle/tail rows and asymmetric truncation are rejected; intersection/minimum-length fusion is prohibited.
4. Require identical key **order**. A permutation is `row_order`, not alignment. Any reindex must be explicit, one-to-one, independently reviewed and recorded before production fusion; this tool never reorders.
5. At each matching row require equal parent identity, raw bytes digest, source, canonical label, split, seed and fold. Branch-specific model/preprocessing declarations may differ.
6. Return `SIDECARS_ALIGNED`, exit 0, only for consistent declared sidecars; otherwise `REJECTED`, exit 2, with issue codes. Both statuses include `scope=declared_metadata_only` and `feature_bytes_verified=false`.

**Limits:** If both sidecars invent the same IDs, omit the same rows, lie about actual feature row counts or associate correct IDs with wrong feature vectors, self-consistency checks cannot detect that. Complete population and feature-byte binding must be verified by a separate approved producer/ingestion receipt. Passing this tool does not establish leakage-free data, correct model features, a complete dataset, or accurate metrics.

## 4. Current implementation coverage

All M references mean main `35774bdf002a4e4a98d7392841548debefd35862`; J means JT PR4 at `c252df621956f0d226cc96714d8b0de2aaf06b67`, unmerged when inspected.

| Path | Current evidence | Contract gap |
|---|---|---|
| M `extract_clip_layers.py`, `extract_dino.py` | Save source-prefixed feature/label arrays; no stable row/parent IDs in reviewed writes | No complete source identity, cache sidecar, condition/split ledger or cross-block identity proof |
| M `fusion_pair.py`, `paired_systems.py` | Minimum-length truncation and positional pairing | Cannot reject equal-length permutations or unknown skipped/missing rows |
| M `verify_pipeline.py` | Available feature/label length comparisons and row-index split checks | Not semantic identity, parent isolation or complete expected-key validation |
| J `data/parquet_source.py` | Physical shard `Sample.index`, decode-open exceptions skipped | Index could support provenance, but source revision/hash/parent mapping and downstream persistence still needed. PIL lazy decode failures after opening may follow a different path; not exercised here |
| J WildFake extraction notebook | Writes l10/dino/y/group/condition/dims in iteration order | No immutable dataset revision/shard/source-row/parent identity ledger persisted in the reviewed base cache write |
| J `freeze.py::build_bundle_from_caches` | Checks DINO `index` range/uniqueness and label/group/condition equality against `clip[index]` | Better checks than M, but not complete source/parent identity. The subsequent split/train indexes full CLIP groups and `clip`/`dino` directly, without an explicit common-coordinate reindex. A nonidentity permutation or subset needs JT confirmation; static risk, not a demonstrated failure on the actual frozen inputs |

The PR4 `index` is an offset into a particular base cache, not automatically a physical dataset row. Its validity depends on the exact referenced cache hash/order. Reconstructing identities from class labels, array length or synthetic IDs is forbidden.

## 5. Reproducible synthetic checks

```bash
python -m unittest discover -s tests -v
python scripts/audit_cache_identity.py clip.identity.json dino.identity.json
```

The first command creates temporary **synthetic** ledgers inside the workspace and exercises the real CLI. No dataset/model/dependency installation is required. The second command is for producer-supplied complete sidecars; none exist for the historical real caches in this checkout.

The 20 tests cover aligned inputs with different branch preprocessing; equal-size reorder; missing middle/tail rows; false declared length; duplicate input/index; missing fields; changed revision/shard/condition; label/hash/parent/source/seed/fold mismatch; same-parent cross-partition/semantic conflict; mixed assignments; invalid types/empty/nonobject input; malformed JSON and missing files. RED tests were observed before implementation; full Stage B test discovery then passed. This is synthetic contract validation, **not Stage C real-data leakage verification**.

## 6. Before Stage C or production integration

Obtain owner-approved real inputs and population membership, immutable revisions/hashes, physical row and parent mapping, actual feature-array shape/hash binding, split/selection receipts and an isolated environment. JT/LJ must approve any producer/fusion integration; BK must confirm ablation inputs; YR must preserve scope in result tables. No production integration or identity backfill is performed in Stage B.
