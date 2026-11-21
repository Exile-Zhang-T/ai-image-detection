# Ablation Plan (v0.6)

Status: v0.6 (2026-11-21) completes the WildFake five-seed S5/S6 comparison and
records the frozen seed-0 reference. v0.5 (2026-11-18) corrected S7 to the raw
71-d spectral row and records the paper-v1 projected-CLIP distinction from JC's
review. v0.4 (2026-11-12) added the paper-v1 shard-0 table and refreshed the
merged-main provenance. v0.3 (2026-11-06) corrected the shard-scope and
preprocessing labels after the Stage A provenance review in PR #5. It incorporates
the scope decisions in #2 (2026-11-05) and the provisional freeze in
`docs/MODEL_FREEZE.md` (merged via PR #4).
Owner: ZHANG, Bingkun [BK]. Branch: `member/bk/final-ablation`.

This document defines the comparison matrix, the protocol that makes rows
comparable, and the acceptance criteria for the ablation table. It does not report
final numbers. Cells are filled only from frozen artifacts; anything not yet
available is marked `PENDING_ASSET`, `PENDING_DECISION`, or `PENDING_ADAPTER`,
never estimated.

## 1. Scope

In scope for Nov 9:

- the matrix definition (systems, controls, metrics);
- a runnable harness (`scripts/ablation_matrix.py`);
- a provisional table (`results/ablation_summary.json`,
  `docs/ablation-results.md`) populated from the repository's Oct 18 GenImage
  artifacts, with pending cells marked.

In scope for Nov 22:

- the final comparison table on `research-handoff-wildfake-30k`, main figures, and
  the Method/Ablation text.

Out of scope:

- threshold selection and calibration (JT);
- the single-image CLI and its JSON contract (LJ);
- paper/deck layout and terminology (YR).

## 2. Questions the matrix must answer

- **Q1.** Does CLIP-only beat DINO-only under generator shift, on the same split?
- **Q2.** Does DINO patch-token mean beat DINO patch-token std?
- **Q3.** Does late fusion beat feature concatenation, and on which target?
- **Q4.** On WildFake, does the DINO branch's native preprocessing beat the
  canonicalised variant? (The historical GenImage DINO rows are canonical, so Q4
  is not answerable on GenImage.)
- **Q5.** Does the frequency/spectral baseline close any part of the gap?
- **Q6.** Which branch carries the fusion gain: CLIP, DINO mean, or the combination?

## 3. Systems

| id | system | representation | dim | fit | GenImage status | WildFake status | source |
|---|---|---|---|---|---|---|---|
| S0 | CLIP-only | CLIP ViT-B/32 `hidden_states[10][:, 0]`, canonical 128/Lanczos/q90 | 768 | L2 LR, C grid (freeze C=0.01) | reference (pooled 3-shard) | reference (val 0.9701) | `summary_metrics.json#fusion`; `MODEL_FREEZE.md` |
| S1 | DINO CLS | DINOv2-small CLS, canonical 128/Lanczos/q90 | 384 | L2 LR, C grid | reference (shard 0) | pending | `results-2026-10-18.md` §12 |
| S2 | DINO patch std | DINOv2-small patch-token std, canonical 128/Lanczos/q90 | 384 | L2 LR, C grid | reference (pooled 3-shard) | pending | `summary_metrics.json#fusion` |
| S3 | DINO mean | DINOv2-small patch-token mean, canonical 128/Lanczos/q90 | 384 | L2 LR, C grid (freeze C=1.0) | reference (shard 0) | reference (val 0.9598, native) | `results-2026-10-18.md` §12; `MODEL_FREEZE.md` |
| S4 | CLIP + patch-std concat | S0 + S2, block-standardised, canonical | 1152 | L2 LR, C grid | reference (pooled 3-shard) | pending | `summary_metrics.json#fusion` |
| S5 | CLIP + DINO-mean late fusion | S0 (canonical CLIP) + DINO mean (native), separate probes, 50:50 probability average | 768 + 384 | two probes, C 0.01/1.0 | `PENDING_ASSET` | **frozen seed-0 final** (val 0.9785, test 0.9761); five-seed 0.9768/0.9768 | GenImage: `PENDING_ASSET`; WildFake: `docs/MODEL_FREEZE.md`, `results/ablation_s5_s6_final.json` |
| S6 | Canonicalised fusion | S0 (canonical CLIP) + DINO mean (canonical), 50:50 late fusion | 768 + 384 | two probes | `PENDING_ASSET` | **five-seed complete** (val 0.9711, test 0.9707) | GenImage: `PENDING_ASSET`; WildFake: `results/ablation_s5_s6_final.json` |
| S7 | Frequency/spectral baseline | 71-d raw spectral profile (64 radial bins + 4 high-pass statistics + 3 peak statistics), canonical 128/Lanczos/q90 | 71 | L2 LR | reference (shard 0) | pending | `results-2026-10-18.md` §4 |

Notes:

- **S5 is the frozen final system**, model version
  `wildfake-clipdino-mean-latefusion-v1`; S4 is a comparison row. On WildFake, S6
  is the canonical-DINO control. The five-seed S5/S6 comparison is complete:
  S5 test 0.9768 ± 0.0025, S6 test 0.9707 ± 0.0029, S6 − S5 = −0.0061 ± 0.0007
  (`results/ablation_s5_s6_final.json`).
- **Shard scope is not two-shard.** S0/S2/S4 are pooled over three shards. The
  README's frozen-detector table says "Pooled over three shards" and its numbers
  match `fusion` exactly; `replication.pooled` is 0.850/0.851. `layers` is the
  table that matches §17's two-shard replication (0.835/0.832). The v0.2 label
  came from `summary_metrics.json`'s `_note`, which is stale for `fusion`.
- **Preprocessing scope is canonical.** The historical GenImage DINO rows (S1/S2/S3)
  are canonical 128/Lanczos/q90, not native: `results-2026-10-18.md` §12 says
  "same 128x128 Lanczos preprocessing", and `scripts/extract_dino.py` canonicalises.
  Native DINO exists only in the WildFake freeze (S5). The S3 WildFake reference
  (0.9598) is the native DINO mean, not the canonical GenImage row.
- **S5/S6 GenImage are not computable from the existing caches.** S5 needs a native
  DINO GenImage mean cache; the historical S3 cache is canonical. S6 needs a
  canonical DINO mean cache. Both stay `PENDING_ASSET` on GenImage; this is a
  separate scope from the completed WildFake comparison.
- **S6 isolates preprocessing only on WildFake.** On GenImage, S3 is already
  canonical, so S6 there is a fusion-mechanism row, not a native-vs-canonical
  control.
- **The pooled S0 row in this plan is 768-d**, not 512-d: the layer cache stores
  `hidden_states[10][:, 0]`. The 512-d vector is the projected `image_embeds`,
  which is not used by the frozen detector. The pooled S4 row is therefore
  768 + 384 = **1152-d**, not 896-d. The paper-v1 insert is a different slice:
  it uses the historical projected CLIP-global row (512/896-d) and is labelled
  separately.
- **S7 is raw spectral, not the 68-d shape variant.** The main-table row is the
  71-d raw spectral profile from `results-2026-10-18.md` §4 (64 radial bins plus
  high-pass and peak statistics). The 68-d scale-invariant shape variant is
  0.949/0.646/0.897 in §9.2 and is appendix/negative-control material; it is not
  the main-table S7 row.
- **The paper-v1 insert is a separate representation slice.** `docs/ablation-paper-v1.md`
  uses the historical projected CLIP-global row (512-d, concat 896-d) with five-seed
  std. The pooled S0/S4 rows in this plan are the L10 pooled artifact (768/1152-d).
  Do not treat the two as the same representation or compare their numbers directly.
- **S7 is the only proposal baseline** in scope: frequency/spectral, reusing the
  existing spectral code and results. ResNet-50/DeiT are future work, not Nov 9.
- PCA variants, CLIP patch-std alone, and the remaining exploratory mechanisms are
  appendix/negative-control material, not main-table rows.

## 4. Controls

| control | what it rules out | evidence |
|---|---|---|
| Canonicalisation grid: 96/128/256, bilinear vs Lanczos | container, native resolution, resampling kernel | `results-2026-10-18.md` §2 |
| Matched-size ProGAN, 5 held-out classes | benchmark construction and content prior | `results-2026-10-18.md` §10 |
| Leave-one-generator-out on CNNDetection | generator shift vs real-domain shift | `results-2026-10-18.md` §11 |
| Content-subspace projection (top-2) | content-aligned signal | `results-2026-10-18.md` §6 |
| DINO native vs canonical mean | DINO preprocessing shortcut | S5 vs S6 (WildFake only; GenImage has no native DINO row) |
| Label shuffle (20 runs) and real-vs-real | split or cache leakage | `verification.md` §1 |
| Shard replication 0/1/2 + pooled | seed-only error bars | `summary_metrics.json#replication`; `results-2026-10-18.md` §17 |
| WildFake W-SEEN vs W-LOGO | in-distribution vs cross-generator claim | `evaluation-protocol.md` §1 |

The main table reports the GenImage G-FIX comparison for Nov 9. The controls are not
extra rows; they are reported once, with the effect size that justifies the protocol.

## 5. Protocol

| id | data_id | protocol | split | seeds | use |
|---|---|---|---|---|---|
| G-FIX | `repo-2026-10-18` | `genimage-50-15-35-pooled-3shard` (S0/S2/S4) and `genimage-50-15-35-shard0` (S1/S3/S7) | 50/15/35, real + BigGAN train, ADM/GLIDE unseen | 0–4 | Nov 9 provisional table |
| W-SEEN | `research-handoff-wildfake-30k` | `wildfake-70-15-15` | 70/15/15, stratified by `group x condition` | 0–4 (freeze evaluation uses seed 0) | Nov 22 final table |

Rules:

- **One row, one data_id and one protocol.** Never compute a Δ between rows from
  different protocols, even if the system is the same.
- **Shard scope is part of `protocol`.** S0/S2/S4 are `pooled-3shard`;
  S1/S3/S7 are `shard0`. Do not write `two-shard` for the fusion rows.
- **Condition is part of the row.** Historical GenImage DINO is canonical, not
  native. A Δ across conditions is not a model comparison.
- **Do not mix** `repo-2026-10-18` numbers with `research-handoff-wildfake-30k`
  numbers. The final table uses the WildFake manifest; the Nov 9 table uses the
  repository artifacts.
- **Probe.** StandardScaler + balanced L2 logistic regression; C selected on the
  validation split from `{0.001, 0.01, 0.1, 1.0}`. The frozen model uses C=0.01
  for CLIP and C=1.0 for DINO mean.
- **Metric.** AUROC is primary; TPR at 1% FPR is secondary. Report mean ± std over
  five seeds, per shard and pooled, separately.
- **Comparison.** Paired bootstrap on identical test samples, 600–800 resamples.
  Report ΔAUROC, 95% CI, and p(≤0). A fusion gain counts only if the CI excludes 0
  on the stated target.
- **Thresholds.** No threshold tuning and no calibration in this matrix. The frozen
  threshold `0.8605600703803945` is reported only in the WildFake reference block;
  it is the 99th percentile of validation-real fusion scores.
- **Late fusion.** S5/S6 are not single-key probes. Their GenImage numbers must come
  from a dedicated late-fusion run, not from `scripts/ablation_matrix.py`'s
  single-key mode.

## 6. Table schema

| system | features | dim | condition | data_id | protocol | seed_set | source_path | seen | ADM | GLIDE | Δ vs S0 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|

Rules:

- `status` is one of `ok`, `reference`, `DOCUMENTED-ONLY`, `PENDING_ASSET`,
  `PENDING_DECISION`, `PENDING_ADAPTER`.
- `reference` means transcribed from a tracked artifact; `DOCUMENTED-ONLY` means
  not reproduced in a clean checkout (PR #5 Stage A). GenImage rows carry both.
- `condition` is `canonical-128-lanczos-q90`, `native`, or a per-branch
  combination for S5/S6.
- `Δ` is only filled when both rows share `data_id`, `protocol`, `seed_set`, and
  `condition`.
- A missing cell is written as `PENDING_*`, not as an empty string or a guess.
- `source_path` points to the exact JSON/table/cache that produced the row.

## 7. Acceptance criteria

1. Every cell is traceable to a `source_path` plus `data_id`, `protocol`, and
   `condition`.
2. All rows in a comparison share the same split, seed set, shard scope, and
   preprocessing condition, or the exception is documented.
3. Mean and variance are reported; a single-seed number is not accepted as final.
4. The fusion claim is stated as "beats the single branch on target X" only when the
   paired CI excludes 0; otherwise it is "not established".
5. Pending cells are marked, not estimated.
6. `python scripts/ablation_matrix.py --render-only` works on a clean clone with no
   data and no model weights.
7. The final table is regenerated from a frozen cache, not hand-edited. **Not met
   for the Nov 9 provisional table**: it is transcribed from tracked JSON because
   the GenImage cache is `PENDING_ASSET`.

## 8. Reference points

### GenImage, `repo-2026-10-18`

| system | seen | ADM | GLIDE | source | note |
|---|---:|---:|---:|---|---|
| S0 CLIP | 0.9991 | 0.8500 | 0.8510 | `summary_metrics.json#fusion` | pooled 3-shard |
| S2 DINO patch std | 0.9717 | 0.7672 | 0.6518 | `summary_metrics.json#fusion` | pooled 3-shard |
| S4 concat | 0.9995 | 0.8774 | 0.8657 | `summary_metrics.json#fusion` | pooled 3-shard |
| S1 DINO CLS | 0.995 | 0.733 | 0.847 | `results-2026-10-18.md` §12 | shard 0 |
| S3 DINO mean | 0.997 | 0.749 | 0.860 | `results-2026-10-18.md` §12 | shard 0 |
| S7 spectral | 0.957 | 0.694 | 0.918 | `results-2026-10-18.md` §4 | shard 0 |

Do not compare the pooled rows with the shard-0 rows. The S2 gap is a scope
difference, not a contradiction: §12 reports 0.788/0.795 on shard 0, while the
pooled fusion table reports 0.767/0.652. The table above uses the pooled value so
S0/S2/S4 stay comparable; the shard-0 alternative is recorded in
`docs/ablation-results.md`. Both values are kept; neither is "the" S2 number
without its shard scope.

All GenImage rows above are canonical 128/Lanczos/q90. Historical DINO is not
native; native DINO appears only in the WildFake freeze (S5).

### WildFake, `research-handoff-wildfake-30k`

| measurement | value | source |
|---|---:|---|
| CLIP validation AUROC | 0.9701 | `MODEL_FREEZE.md` |
| DINO mean validation AUROC | 0.9598 | `MODEL_FREEZE.md` |
| Fusion validation AUROC | 0.9785 | `MODEL_FREEZE.md` |
| Held-out test AUROC | 0.9761 | `MODEL_FREEZE.md` |
| Test TPR at 1% FPR | 0.6837 | `MODEL_FREEZE.md` |
| Frozen threshold | 0.8605600703803945 | `MODEL_FREEZE.md` |

These are W-SEEN numbers: every generator and real source appears in training and
test. They are not a LOGO estimate and must not be compared with GenImage or with
OpenFake/StyleGAN3/Reddit results without carrying the data and protocol labels.

## 9. Data provenance and known gaps

- Repository state: `main@4ac8f15` (2026-11-11).
- Freeze: `docs/MODEL_FREEZE.md` (merged via PR #4), model
  `wildfake-clipdino-mean-latefusion-v1`.
- Data manifest: PR #5, `docs/data-manifest.md`; evaluation protocol: PR #6,
  `docs/evaluation-protocol.md`.
- PR #5 (Stage A) labels the historical GenImage numbers `DOCUMENTED-ONLY`:
  `data/raw` and the four feature caches are absent, and no sample IDs or
  checksums were retained. The Nov 9 table uses that label.
- Shard scope: S0/S2/S4 are pooled over three shards (README;
  `summary_metrics.replication.pooled`); S1/S3/S7 are shard 0.
  `scripts/fetch_data.py` implements only `--pilot` (shard 0), so the three-shard
  acquisition path is not reproducible from tracked code. Cache manifest:
  `PENDING_ASSET`.
- Preprocessing: GenImage CLIP and DINO rows are canonical 128/Lanczos/q90.
  Native DINO is only in the WildFake freeze (S5). `scripts/extract_dino.py`
  canonicalises; the v0.2 "native input" label for S1/S2/S3 was wrong.
- Row alignment: CLIP/DINO caches do not persist stable row IDs; fusion joins by
  minimum length and index (PR #5 §7). S4's historical alignment is `UNVERIFIED`.
- WildFake feature caches: private Kaggle dataset
  `exile86/uncharted-wildfake-30k-feature-handoff`; paths, sizes and SHA-256 are in
  `artifacts/manifests/wildfake-30k.json`. JT's PR #5 comment confirms the current
  30k handoff is identity-ordered (`index == arange(30000)`) and the exporter
  rejects non-covering or duplicate indices (`abf33f8`). The three WildFake caches
  used for S5/S6 were independently verified on 2026-11-21: all 30,000 rows,
  `index == arange(30000)`, and aligned `y/group/condition`. This does not cover
  the historical GenImage caches.
- GenImage caches (`experiments/features_*.npz`) are not in Git. Path/checksum:
  `PENDING_ASSET`.
- `src/aidetect/data/` is present on main (merged via PR #4). Re-extraction still
  needs raw data and feature caches; cache-backed work can continue only if a
  cache is supplied.
- The late-fusion and canonicalised-fusion rows have **no frozen GenImage numbers**
  and no matching caches: S5 needs native DINO GenImage mean, S6 needs canonical
  DINO mean. They stay `PENDING_ASSET` unless a dedicated run is authorised.
- `experiments/*.json` is ignored; the tracked result paths are
  `results/ablation_summary.json` and `docs/ablation-results.md`.

## 10. Timeline

| date | deliverable |
|---|---|
| Nov 5 | plan v0.2; results scaffold; matrix aligned with #2 and PR #4 |
| Nov 6–7 | review JC's PR #5; correct shard-scope/preprocessing labels (v0.3); fill rows that have frozen GenImage sources |
| Nov 8 | review and merge PR #3 |
| Nov 9 | milestone: matrix + harness + provisional table |
| Nov 15 | paper v1: shard-0 five-seed ablation table, figure, Method/Ablation text |
| Nov 22 | final WildFake table and figures |

Actual status on 2026-11-21: PR #3 merged on 2026-11-18 (`454bc46`); PR #9
(`member/bk/final-ablation`) contains the completed five-seed S5/S6 comparison and
is open for review. The 11/15 paper-v1 table is tracked in `docs/ablation-paper-v1.md`;
it is a shard-0 table and does not replace the pooled Nov 9 table.

## 11. Decision log (#2 and PR #5 review, 2026-11-05/06)

| # | decision |
|---|---|
| 1 | Nov 9 uses option (a): documented matrix + harness + table from frozen artifacts; no fresh full runs |
| 2 | Proposal baseline is frequency/spectral only; no ResNet-50/DeiT for Nov 9 |
| 3 | "canonical" means canonicalisation, not CCA |
| 4 | Provisional final is CLIP L10 CLS + DINO mean, 50:50 late fusion; CLIP CLS is 768-d |
| 5 | Main table has eight rows; the 44 mechanisms are appendix/negative-control material |
| 6 | Nov 9 uses `repo-2026-10-18`; the final table uses `research-handoff-wildfake-30k` |
| 7 | Caches stay outside Git; handoff manifest records paths, sizes, SHA-256 |
| 8 | `src/aidetect/data/` is fixed in a separate PR |
| 9 | GenImage 50/15/35; WildFake 70/15/15; never mix |
| 10 | Machine-readable table: `results/ablation_summary.json`; human-readable: `docs/ablation-results.md` |
| 11 | JC reviews PR #3; keep `member/bk/ablation` and `[BK]` |
| 12 | S0/S2/S4 are pooled over three shards, not two-shard; S1/S3/S7 are shard 0. Shard scope is part of `protocol`. |
| 13 | Historical GenImage DINO rows are canonical 128/Lanczos/q90; native DINO is only the WildFake freeze. Q4 is WildFake-only. |
| 14 | Historical GenImage numbers are `DOCUMENTED-ONLY` until a cache manifest exists; PR #5 Stage A. |

## 12. Non-goals

- No new backbone family beyond the frequency/spectral baseline.
- No ResNet-50 or DeiT training for Nov 9.
- No threshold tuning on test data.
- No calibration or coverage claims.
- No paper/deck edits.
- No new dataset download.
