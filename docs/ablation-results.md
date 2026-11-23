# Ablation Results (provisional scaffold, v0.4)

Status: provisional, populated from `repo-2026-10-18` GenImage artifacts.
v0.4 (2026-11-18) corrects S7 to the raw 71-d spectral row and cross-references the
paper-v1 projected-CLIP table. v0.3 (2026-11-06) corrected the shard-scope and
preprocessing labels after PR #5.
Owner: ZHANG, Bingkun [BK]. Plan: `docs/ablation-plan.md`.
Machine-readable source: `results/ablation_summary.json`.
11/22 final status: `docs/ablation-final.md` (Panel A final; WildFake S5/S6 five-seed complete). GenImage S5/S6 remain out of scope.

This file is the human-readable table for the Nov 9 milestone. It is **not** the
final paper table: the final table will use `research-handoff-wildfake-30k` and the
frozen model in `docs/MODEL_FREEZE.md` (merged via PR #4). The paper-v1 shard-0
table is in `docs/ablation-paper-v1.md`. Every cell below is either sourced or
marked `PENDING_ASSET`; nothing is estimated.

## Nov 9 snapshot

- **Numbers and rows frozen at `2af7f02`** (2026-11-07). This note is metadata;
  no numeric changes after the snapshot.
- **Scope:** GenImage 8-row ablation matrix, harness, and provisional table for
  the Nov 9 milestone.
- **Evidence:** GenImage rows are `DOCUMENTED-ONLY`; S5/S6 are `PENDING_ASSET`;
  there is no sample-level manifest.
- **Not the paper-final table:** the final WildFake table is Nov 22.
- **Reproduction:** `python scripts/ablation_matrix.py --render-only`.
  Cache-backed runs write `experiments/ablation_run.json`, not this table.

## 1. Protocol

| field | value |
|---|---|
| data_id | `repo-2026-10-18` |
| protocol | `genimage-50-15-35-pooled-3shard` (S0/S2/S4) and `genimage-50-15-35-shard0` (S1/S3/S7) |
| condition | canonical 128/Lanczos/q90 for all GenImage rows |
| evidence | `DOCUMENTED-ONLY` (transcribed from tracked artifacts; not reproduced) |
| split | 50/15/35; real + BigGAN train; ADM/GLIDE unseen test |
| seeds | 0–4 |
| probe | StandardScaler + balanced L2 logistic regression; C selected on validation |
| metric | AUROC; mean ± std over five seeds |
| threshold | not tuned in this table |

Do not mix these numbers with `research-handoff-wildfake-30k`, OpenFake, StyleGAN3,
or Reddit results. The protocol and data labels are part of the number.

## 2. Main table

| ID | system | condition | Seen | ADM | GLIDE | data_id / protocol | source | status |
|---|---|---|---:|---:|---:|---|---|---|
| S0 | CLIP L10 | canonical | 0.9991 | 0.8500 | 0.8510 | `repo-2026-10-18` / pooled-3shard | `summary_metrics.json#fusion` | reference |
| S1 | DINO CLS | canonical | 0.995 | 0.733 | 0.847 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §12 | reference |
| S2 | DINO patch std | canonical | 0.9717 | 0.7672 | 0.6518 | `repo-2026-10-18` / pooled-3shard | `summary_metrics.json#fusion` | reference |
| S3 | DINO mean | canonical | 0.997 | 0.749 | 0.860 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §12 | reference |
| S4 | CLIP + patch-std concat | canonical | 0.9995 | 0.8774 | 0.8657 | `repo-2026-10-18` / pooled-3shard | `summary_metrics.json#fusion` | reference |
| S5 | CLIP + DINO-mean late fusion | CLIP canonical / DINO native | — | — | — | `repo-2026-10-18` / pending | `PENDING_ASSET` | `PENDING_ASSET` |
| S6 | Canonicalised fusion | CLIP canonical / DINO canonical | — | — | — | `repo-2026-10-18` / pending | `PENDING_ASSET` | `PENDING_ASSET` |
| S7 | Raw frequency/spectral (71-d) | canonical | 0.957 | 0.694 | 0.918 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §4 | reference |

All `reference` rows are `DOCUMENTED-ONLY`: they are transcribed from tracked
artifacts, not regenerated in a clean checkout (PR #5 Stage A). The paper-v1
insert (`docs/ablation-paper-v1.md`) uses the historical projected CLIP-global
row for S0/S4 (512/896-d), while the pooled S0/S4 rows here are the L10 pooled
artifact (768/1152-d). Do not merge those two representations or tables.

## 3. Comparability notes

1. **Pooled vs shard 0.** S0/S2/S4 are pooled over three shards (README's frozen
   table; `summary_metrics.replication.pooled`), not two-shard. S1/S3/S7 are
   shard-0 runs. They are not directly comparable. No Δ is reported across these
   scopes.
2. **S2 has two values.** The shard-0 table reports 0.788 ADM / 0.795 GLIDE, while
   the pooled fusion table reports 0.767 / 0.652. This is a shard-scope
   difference, not a contradiction; both values are retained. The pooled value is
   used above so S0/S2/S4 stay on one scope. Cache lineage is still pending.
3. **All GenImage rows are canonical 128/Lanczos/q90.** The v0.2 "native input"
   label for S1/S2/S3 was wrong: §12 says "same 128x128 Lanczos preprocessing" and
   `scripts/extract_dino.py` canonicalises. Native DINO exists only in the WildFake
   freeze (S5). Q4 is therefore WildFake-only.
4. **S4 is a comparison, not the final system.** The frozen final is S5
   (`wildfake-clipdino-mean-latefusion-v1`).
5. **S4's row alignment is UNVERIFIED.** CLIP and DINO caches do not persist stable
   row IDs; fusion joins by minimum length and index (PR #5 §7). The pooled
   GenImage cache is absent, so 0.8774/0.8657 are documented, not reproduced.
6. **S5/S6 have no frozen GenImage numbers or matching caches.** S5 needs a native
   DINO GenImage mean cache; S6 needs a canonical DINO mean cache. They are
   late-fusion systems, not single-key probes, and `scripts/ablation_matrix.py`
   does not evaluate them in single-key mode. Their `source_path` is
   `PENDING_ASSET`; the WildFake numbers live only in §4, under the WildFake
   data_id. Do not attach a WildFake path to a GenImage row.
7. **S7 is the proposal baseline.** It reuses the existing raw 71-d spectral
   features and result table; it is not a new model. The 68-d scale-invariant
   shape variant is 0.949/0.646/0.897 and is not the main-table S7 row.

## 4. WildFake reference (separate data, not a main-table row)

| measurement | value | source |
|---|---:|---|
| CLIP validation AUROC | 0.9701 | `MODEL_FREEZE.md` |
| DINO mean validation AUROC | 0.9598 | `MODEL_FREEZE.md` |
| Fusion validation AUROC | 0.9785 | `MODEL_FREEZE.md` |
| Held-out test AUROC | 0.9761 | `MODEL_FREEZE.md` |
| Test TPR at 1% FPR | 0.6837 | `MODEL_FREEZE.md` |
| Frozen threshold | 0.8605600703803945 | `MODEL_FREEZE.md` |

Protocol: `research-handoff-wildfake-30k`, `wildfake-70-15-15`, seed 0 for the
freeze evaluation. Condition: CLIP canonical 128/Lanczos/q90; DINO native. Cache
identity: `index == arange(30000)`; the exporter rejects non-covering or duplicate
indices and reorders non-identity permutations (`abf33f8`). The canonical cache was
independently verified on 2026-11-21: 30,000 rows, `index == arange(30000)`, and
aligned labels/groups/conditions. This is W-SEEN
(in-distribution), not LOGO. Do not compare it with the GenImage table above.

## 5. Reproduction

Reference tables (no data, no model):

```bash
python scripts/ablation_matrix.py --render-only
```

`--render-only` also prints the stale `summary_metrics._note`; the tables above
use the corrected `pooled-3shard` label.

Single-key probes on the pooled GenImage cache:

```bash
python scripts/ablation_matrix.py \
  --cache /path/to/features_3shard.npz \
  --keys l10,dino_patch_std \
  --protocol genimage-50-15-35-pooled-3shard \
  --out experiments/ablation_run.json
```

The run artifact is gitignored and does not modify `results/ablation_summary.json`.
The harness refuses to overwrite that curated table unless `--force` is passed.

Late fusion (S5/S6) must be regenerated with a dedicated late-fusion script or from
the frozen bundle; the single-key harness above is not sufficient.

## 6. Open gaps

- GenImage cache path/checksum for a cache-backed smoke run: `PENDING_ASSET`.
- S5/S6 GenImage numbers: `PENDING_ASSET`; S5 needs native DINO mean, S6 needs
  canonical DINO mean.
- S2 shard-0 vs pooled gap: explained as scope, not resolved at sample level;
  cache lineage pending.
- S4 row alignment: `UNVERIFIED`.
- Three-shard acquisition path: `scripts/fetch_data.py` implements only `--pilot`
  (shard 0); not reproducible from tracked code.
- `wildfake_dino_canon_mean.npz` index base: confirmed identity on 2026-11-21;
  five-seed S6 result is in `docs/ablation-final.md`.
- `MODEL_FREEZE.md` is on main (merged via PR #4); `data-manifest.md` is still on
  PR #5. Update that link after #5 merges.
