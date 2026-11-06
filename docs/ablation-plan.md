# Ablation Plan (v0.2)

Status: draft for the Nov 9 milestone. This version incorporates the scope decisions
in #2 (2026-11-05) and the provisional freeze in PR #4
(`member/jt/model-freeze:docs/MODEL_FREEZE.md`).
Owner: ZHANG, Bingkun [BK]. Branch: `member/bk/ablation`.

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
- **Q4.** Does the DINO branch's native preprocessing beat the canonicalised variant?
- **Q5.** Does the frequency/spectral baseline close any part of the gap?
- **Q6.** Which branch carries the fusion gain: CLIP, DINO mean, or the combination?

## 3. Systems

| id | system | representation | dim | fit | GenImage status | WildFake status | source |
|---|---|---|---|---|---|---|---|
| S0 | CLIP-only | CLIP ViT-B/32 `hidden_states[10][:, 0]`, canonical 128/Lanczos/q90 | 768 | L2 LR, C grid (freeze C=0.01) | reference | reference (val 0.9701) | `summary_metrics.json#fusion`; `MODEL_FREEZE.md` |
| S1 | DINO CLS | DINOv2-small CLS, native input | 384 | L2 LR, C grid | reference (shard 0) | pending | `results-2026-10-18.md` §12 |
| S2 | DINO patch std | DINOv2-small patch-token std, native input | 384 | L2 LR, C grid | reference (two-shard) | pending | `summary_metrics.json#fusion` |
| S3 | DINO mean | DINOv2-small patch-token mean, native input | 384 | L2 LR, C grid (freeze C=1.0) | reference (shard 0) | reference (val 0.9598) | `results-2026-10-18.md` §12; `MODEL_FREEZE.md` |
| S4 | CLIP + patch-std concat | S0 + S2, block-standardised | 1152 | L2 LR, C grid | reference (two-shard) | pending | `summary_metrics.json#fusion` |
| S5 | CLIP + DINO-mean late fusion | S0 + S3, separate scalers/probes, 50:50 positive-probability average | 768 + 384 | two probes, C 0.01/1.0 | `PENDING_ASSET` | **frozen final** (val 0.9785, test 0.9761) | GenImage: `PENDING_ASSET`; WildFake: PR #4 `docs/MODEL_FREEZE.md` |
| S6 | Canonicalised fusion | S0 + DINO mean on canonical images, 50:50 late fusion | 768 + 384 | two probes | `PENDING_ASSET` | `PENDING_ASSET` | GenImage: `PENDING_ASSET`; WildFake: `wildfake_dino_canon_mean.npz` |
| S7 | Frequency/spectral baseline | 68-d scale-invariant spectral shape | 68 | L2 LR | reference (shard 0) | pending | `results-2026-10-18.md` §4 |

Notes:

- **S5 is the provisional final system**, model version
  `wildfake-clipdino-mean-latefusion-v1`; it replaces the earlier
  patch-std concatenation as the final row. S4 is now a comparison row.
- **S0 is 768-d**, not 512-d: the layer cache stores `hidden_states[10][:, 0]`.
  The 512-d vector is the projected `image_embeds`, which is not used by the
  frozen detector. S4 is therefore 768 + 384 = **1152-d**, not 896-d.
- **S6 isolates the DINO preprocessing choice**: the frozen S5 uses native DINO
  input; S6 uses the canonical DINO mean cache. It is a control, not a second
  final system.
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
| DINO native vs canonical mean | DINO preprocessing shortcut | S5 vs S6 |
| Label shuffle (20 runs) and real-vs-real | split or cache leakage | `verification.md` §1 |
| Shard replication 0/1/2 + pooled | seed-only error bars | `results-2026-10-18.md` §13 |
| WildFake W-SEEN vs W-LOGO | in-distribution vs cross-generator claim | `evaluation-protocol.md` §1 |

The main table reports the GenImage G-FIX comparison for Nov 9. The controls are not
extra rows; they are reported once, with the effect size that justifies the protocol.

## 5. Protocol

| id | data_id | protocol | split | seeds | use |
|---|---|---|---|---|---|
| G-FIX | `repo-2026-10-18` | `genimage-50-15-35` (two-shard or shard 0 per row) | 50/15/35, real + BigGAN train, ADM/GLIDE unseen | 0–4 | Nov 9 provisional table |
| W-SEEN | `research-handoff-wildfake-30k` | `wildfake-70-15-15` | 70/15/15, stratified by `group x condition` | 0–4 (freeze evaluation uses seed 0) | Nov 22 final table |

Rules:

- **One row, one data_id and one protocol.** Never compute a Δ between rows from
  different protocols, even if the system is the same.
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

| system | features | dim | data_id | protocol | seed_set | source_path | seen | ADM | GLIDE | Δ vs S0 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|

Rules:

- `status` is one of `ok`, `reference`, `PENDING_ASSET`, `PENDING_DECISION`,
  `PENDING_ADAPTER`.
- `Δ` is only filled when both rows share `data_id`, `protocol`, and `seed_set`.
- A missing cell is written as `PENDING_*`, not as an empty string or a guess.
- `source_path` points to the exact JSON/table/cache that produced the row.

## 7. Acceptance criteria

1. Every cell is traceable to a `source_path` plus `data_id` and `protocol`.
2. All rows in a comparison share the same split and seed set, or the exception is
   documented.
3. Mean and variance are reported; a single-seed number is not accepted as final.
4. The fusion claim is stated as "beats the single branch on target X" only when the
   paired CI excludes 0; otherwise it is "not established".
5. Pending cells are marked, not estimated.
6. `python scripts/ablation_matrix.py --render-only` works on a clean clone with no
   data and no model weights.
7. The final table is regenerated from a frozen cache, not hand-edited.

## 8. Reference points

### GenImage, `repo-2026-10-18`

| system | seen | ADM | GLIDE | source | note |
|---|---:|---:|---:|---|---|
| S0 CLIP | 0.9991 | 0.8500 | 0.8510 | `summary_metrics.json#fusion` | two-shard |
| S2 DINO patch std | 0.9717 | 0.7672 | 0.6518 | `summary_metrics.json#fusion` | two-shard |
| S4 concat | 0.9995 | 0.8774 | 0.8657 | `summary_metrics.json#fusion` | two-shard |
| S1 DINO CLS | 0.995 | 0.733 | 0.847 | `results-2026-10-18.md` §12 | shard 0 |
| S3 DINO mean | 0.997 | 0.749 | 0.860 | `results-2026-10-18.md` §12 | shard 0 |
| S7 spectral | 0.957 | 0.694 | 0.918 | `results-2026-10-18.md` §4 | shard 0 |

Do not compare the two-shard rows with the shard-0 rows. The S2 discrepancy is
real: §12 reports 0.788/0.795 on shard 0, while the fusion table reports
0.767/0.652 on the two-shard data. The table above uses the fusion-table value so
S0/S2/S4 stay comparable; the alternative is recorded in
`docs/ablation-results.md`.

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

- Repository state: `main@35774bd` (2026-10-18).
- Freeze: PR #4, `docs/MODEL_FREEZE.md`, model
  `wildfake-clipdino-mean-latefusion-v1`.
- Data manifest: PR #5, `docs/data-manifest.md`; evaluation protocol: PR #6,
  `docs/evaluation-protocol.md`.
- WildFake feature caches: private Kaggle dataset
  `exile86/uncharted-wildfake-30k-feature-handoff`; paths, sizes and SHA-256 are in
  `artifacts/manifests/wildfake-30k.json`.
- GenImage caches (`experiments/features_*.npz`) are not in Git. Path/checksum:
  `PENDING_ASSET`.
- `src/aidetect/data/` is absent on main; a separate fix PR is pending. Re-extraction
  is blocked, but cache-backed work can continue.
- The late-fusion and canonicalised-fusion rows have **no frozen GenImage numbers**
  in the repository. They stay `PENDING_ASSET` unless a dedicated run is authorised.
- `experiments/*.json` is ignored; the tracked result paths are
  `results/ablation_summary.json` and `docs/ablation-results.md`.

## 10. Timeline

| date | deliverable |
|---|---|
| Nov 5 | plan v0.2; results scaffold; matrix aligned with #2 and PR #4 |
| Nov 6–7 | review JC's manifest; fill rows that have frozen GenImage sources |
| Nov 8 | review and merge PR #3 |
| Nov 9 | milestone: matrix + harness + provisional table |
| Nov 22 | final WildFake table and figures |

## 11. Decision log (#2, 2026-11-05)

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

## 12. Non-goals

- No new backbone family beyond the frequency/spectral baseline.
- No ResNet-50 or DeiT training for Nov 9.
- No threshold tuning on test data.
- No calibration or coverage claims.
- No paper/deck edits.
- No new dataset download.
