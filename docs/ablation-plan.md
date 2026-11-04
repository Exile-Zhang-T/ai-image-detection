# Ablation Plan (v0)

Status: draft for the Nov 9 milestone. Owner: ZHANG, Bingkun [BK].
Branch: `member/bk/ablation`. Companion scope issue: #2 (see §11).

This document defines the comparison matrix, the protocol that makes rows
comparable, and the acceptance criteria for the ablation table. It does not report
final numbers. Cells are filled only from frozen artifacts; anything not yet
available is marked `PENDING_ASSET` or `PENDING_DECISION`, never estimated.

## 1. Scope

In scope for Nov 9:

- the matrix definition (systems, controls, metrics);
- a runnable harness (`scripts/ablation_matrix.py`);
- a provisional table populated from existing frozen JSON/docs, with pending cells
  marked.

In scope for Nov 22:

- the final comparison table, main figures, and the Method/Ablation text.

Out of scope:

- threshold selection and calibration (JT);
- the single-image CLI and its JSON contract (LJ);
- paper/deck layout and terminology (YR).

## 2. Questions the matrix must answer

- **Q1.** Does CLIP-only beat DINO-only under generator shift, on the same split?
- **Q2.** Does the patch-token standard deviation add anything over the CLS token
  within a backbone?
- **Q3.** Does CLIP+DINO concatenation beat the best single branch, and on which
  unseen generator?
- **Q4.** Does PCA/whitening change the ranking, or only the absolute AUROC?
- **Q5.** Does a canonical/CCA variant add anything beyond concatenation?
- **Q6.** Does one original-proposal baseline close part of the gap, and which one
  is defensible?

## 3. Systems

| id | system | representation | dim | fit | status | source |
|---|---|---|---|---|---|---|
| S0 | CLIP-only | CLIP ViT-B/32 layer-10 CLS | 512 | L2 logistic | ready | `summary_metrics.json` fusion |
| S1 | DINO-only | DINOv2-small CLS | 384 | L2 logistic | ready | `results-2026-10-18.md` §12 |
| S2 | DINO patch std | DINOv2-small patch-token std | 384 | L2 logistic | ready | `summary_metrics.json` fusion |
| S3 | CLIP patch std | CLIP layer-10 patch-token std | 768 | L2 logistic | ready | `results-2026-10-18.md` §4 |
| S4 | Concat | S0 + S2, blocks standardised separately | 896 | L2 logistic | ready | `summary_metrics.json` fusion |
| S5 | PCA variants | S0 or S4, raw-fit + whitened, 64/256 | 64/256 | L2 logistic | script exists | `pca_sweep.py`, `paired_systems.py` |
| S6 | Canonical | TBD: CCA vs canonicalization | TBD | TBD | `PENDING_DECISION` | scope issue Q3 |
| S7 | Proposal baseline | TBD: ResNet-50 / DeiT / frequency | TBD | TBD | `PENDING_DECISION` | scope issue Q2 |

Notes:

- S4 is the current candidate, **not** a frozen final system. `MODEL_FREEZE.md`
  decides the final row; the matrix carries both patch-std and mean-token variants
  until then.
- S6 and S7 cannot be implemented until the scope decisions are answered. They stay
  in the table as explicit pending rows so the matrix boundary is visible.
- Every row must use the same split and seed set. A row that cannot meet that is
  marked `PENDING_PROTOCOL` rather than compared.

## 4. Controls

| control | what it rules out | evidence |
|---|---|---|
| Canonicalisation grid: 96/128/256, bilinear vs Lanczos | container, native resolution, resampling kernel | `results-2026-10-18.md` §2 |
| Matched-size ProGAN, 5 held-out classes | benchmark construction and content prior | `results-2026-10-18.md` §10 |
| Leave-one-generator-out on CNNDetection | generator shift vs real-domain shift | `results-2026-10-18.md` §11 |
| Content-subspace projection (top-2) | content-aligned signal | `results-2026-10-18.md` §6 |
| Label shuffle (20 runs) and real-vs-real | split or cache leakage | `verification.md` §1 |
| Shard replication 0/1/2 + pooled | seed-only error bars | `results-2026-10-18.md` §13 |

The matrix reports the main comparison under the canonicalised pipeline. The
controls are not extra rows in the main table; they are reported once, with the
effect size that justifies the protocol.

## 5. Protocol

- **Split.** 50/15/35 over seeds 0-4, stratified by source. This is provisional
  until JC's `docs/data-manifest.md` freezes.
- **Probe.** StandardScaler + LogisticRegression(C=0.1, balanced, max_iter=3000).
  C is selected on the validation split from `{0.001, 0.01, 0.1, 1.0}`, matching the
  existing scripts.
- **Metric.** AUROC is primary. Report mean ± std over five seeds, per shard and
  pooled, separately.
- **Comparison.** Paired bootstrap on identical test samples, 600-800 resamples.
  Report ΔAUROC, 95% CI, and p(≤0). A fusion gain counts only if the CI excludes 0
  on the stated target.
- **Thresholds.** No threshold tuning and no calibration in this matrix. Those are
  JT's Nov 22 scope.
- **Data version.** Every row records its data version. Never mix two-shard and
  three-shard numbers in one row.

## 6. Table schema

| system | features | seen | ADM | GLIDE | Δ ADM vs S0 | Δ GLIDE vs S0 | data version | seeds | status |
|---|---|---|---|---|---|---|---|---|---|

Rules:

- `status` is one of `ok`, `PENDING_ASSET`, `PENDING_DECISION`, `PENDING_PROTOCOL`.
- `Δ` is only filled when both rows share the same data version and seed set.
- A missing cell is written as `PENDING_*`, not as an empty string or a guess.

## 7. Acceptance criteria

1. Every cell is traceable to a JSON/NPZ path or a section of `docs/`.
2. All rows share the same split and seed set, or the exception is documented.
3. Mean and variance are reported; a single-seed number is not accepted as final.
4. The fusion claim is stated as "beats the single branch on target X" only when the
   paired CI excludes 0; otherwise it is "not established".
5. Pending cells are marked, not estimated.
6. `python scripts/ablation_matrix.py --render-only` works on a clean clone with no
   data and no model weights.
7. The final table is regenerated from a frozen cache, not hand-edited.

## 8. Reference points (orientation only)

These values exist in the current artifacts. They are **not** the final table.

| system | seen | ADM | GLIDE | source |
|---|---:|---:|---:|---|
| CLIP layer 10 | 0.9991 | 0.8500 | 0.8510 | `summary_metrics.json` fusion |
| DINOv2 patch std | 0.9717 | 0.7672 | 0.6518 | `summary_metrics.json` fusion |
| Concat | 0.9995 | 0.8774 | 0.8657 | `summary_metrics.json` fusion |

Additional orientation points:

- Matched-size ProGAN, 5 held-out classes: CLIP 0.924; 40 global statistics 0.534;
  spectral shape 0.504 (`results-2026-10-18.md` §10).
- Negative controls: label shuffle 0.494; real-vs-real 0.481 (`verification.md` §1).

Caveat: `summary_metrics.json`'s `_note` says layers/PCA/fusion use combined
two-shard data, while the README reports pooled three-shard numbers. Check the
shard scope before copying any value into the final table.

## 9. Data provenance and known gaps

- Repository state at the time of writing: `main@35774bd` (2026-10-18).
- `experiments/summary_metrics.json` is the only result JSON tracked in Git.
- Feature caches (`experiments/features_3shard.npz`, `features_clip_layers*.npz`,
  `features_dino.npz`) are gitignored. Path and checksum: `PENDING_ASSET`.
- `src/aidetect/data/` is absent on main, and eight scripts import `iter_parquet`
  from it. Re-extraction is blocked until the packaging rule is fixed; the matrix can
  still run from a cache once its path is provided.
- `MODEL_FREEZE.md` is absent; the final row is `PENDING_DECISION`.
- The original proposal text is not in the repository, so the baseline list in S7 is
  `PENDING_DECISION`.

## 10. Timeline

| date | deliverable |
|---|---|
| Nov 5 | branch `member/bk/ablation`; plan v0; harness v0 |
| Nov 6 | scope answers on the companion issue |
| Nov 7 | draft PR ready; rows with frozen sources populated |
| Nov 8 | review and merge |
| Nov 9 | milestone: matrix + harness + provisional table |
| Nov 22 | final table and figures |

## 11. Open decisions

1. Does "complete the ablation matrix" on Nov 9 mean design + harness + provisional
   table, or fresh runs for every cell?
2. Which proposal baseline is backfilled, and does a frozen backbone + linear probe
   count for ResNet-50?
3. Does "canonical" mean CCA or canonicalisation? If CCA, between which blocks?
4. Is the final row patch-std or mean-token, and should both variants stay in the
   matrix?
5. Is the matrix boundary the five named systems + one baseline, or the "44
   mechanisms" from the Nov 2 progress report?
6. Is the data version the repo's Oct 18 artifacts or the Uncharted/WildFake handoff?

These are tracked in #2. Until they are answered, the
corresponding cells stay `PENDING_DECISION`.

## 12. Non-goals

- No new backbone family beyond the agreed baseline.
- No threshold tuning on test data.
- No calibration or coverage claims.
- No paper/deck edits.
- No new dataset download.
