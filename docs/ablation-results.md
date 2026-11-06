# Ablation Results (provisional scaffold)

Status: provisional, populated from `repo-2026-10-18` GenImage artifacts.
Owner: ZHANG, Bingkun [BK]. Plan: `docs/ablation-plan.md`.
Machine-readable source: `results/ablation_summary.json`.

This file is the human-readable table for the Nov 9 milestone. It is **not** the
final paper table: the final table will use `research-handoff-wildfake-30k` and the
frozen model in PR #4. Every cell below is either sourced or marked
`PENDING_ASSET`; nothing is estimated.

## 1. Protocol

| field | value |
|---|---|
| data_id | `repo-2026-10-18` |
| protocol | `genimage-50-15-35` (two-shard or shard 0 per row) |
| split | 50/15/35; real + BigGAN train; ADM/GLIDE unseen test |
| seeds | 0–4 |
| probe | StandardScaler + balanced L2 logistic regression; C selected on validation |
| metric | AUROC; mean ± std over five seeds |
| threshold | not tuned in this table |

Do not mix these numbers with `research-handoff-wildfake-30k`, OpenFake, StyleGAN3,
or Reddit results. The protocol and data labels are part of the number.

## 2. Main table

| ID | system | Seen | ADM | GLIDE | data_id / protocol | source | status |
|---|---|---:|---:|---:|---|---|---|
| S0 | CLIP L10 | 0.9991 | 0.8500 | 0.8510 | `repo-2026-10-18` / two-shard | `summary_metrics.json#fusion` | reference |
| S1 | DINO CLS | 0.995 | 0.733 | 0.847 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §12 | reference |
| S2 | DINO patch std | 0.9717 | 0.7672 | 0.6518 | `repo-2026-10-18` / two-shard | `summary_metrics.json#fusion` | reference |
| S3 | DINO mean | 0.997 | 0.749 | 0.860 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §12 | reference |
| S4 | CLIP + patch-std concat | 0.9995 | 0.8774 | 0.8657 | `repo-2026-10-18` / two-shard | `summary_metrics.json#fusion` | reference |
| S5 | CLIP + DINO-mean late fusion | — | — | — | `repo-2026-10-18` / pending | `PENDING_ASSET` | `PENDING_ASSET` |
| S6 | Canonicalised fusion | — | — | — | `repo-2026-10-18` / pending | `PENDING_ASSET` | `PENDING_ASSET` |
| S7 | Frequency/spectral | 0.957 | 0.694 | 0.918 | `repo-2026-10-18` / shard 0 | `results-2026-10-18.md` §4 | reference |

## 3. Comparability notes

1. **Two GenImage scopes.** S0/S2/S4 come from the two-shard fusion table; S1/S3/S7
   come from shard-0 runs. They are not directly comparable. No Δ is reported
   across these scopes.
2. **S2 has two values.** The shard-0 table reports 0.788 ADM / 0.795 GLIDE, while
   the fusion table reports 0.767 / 0.652. The two-shard value is used above so
   S0/S2/S4 stay on one scope. This discrepancy must be resolved before the final
   table; it is exactly why `data_id`, `protocol`, and `source_path` are columns.
3. **S4 is a comparison, not the final system.** The frozen final is S5
   (`wildfake-clipdino-mean-latefusion-v1`).
4. **S5/S6 have no frozen GenImage numbers or sources.** They are late-fusion
   systems, not single-key probes, and `scripts/ablation_matrix.py` does not
   evaluate them in single-key mode. Their `source_path` is `PENDING_ASSET`; the
   WildFake numbers live only in §4, under the WildFake data_id. Do not attach a
   WildFake path to a GenImage row.
5. **S7 is the proposal baseline.** It reuses the existing spectral features and
   result table; it is not a new model.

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
freeze evaluation. This is W-SEEN (in-distribution), not LOGO. Do not compare it
with the GenImage table above.

## 5. Reproduction

Reference tables (no data, no model):

```bash
python scripts/ablation_matrix.py --render-only
```

Single-key probes on a combined GenImage cache:

```bash
python scripts/ablation_matrix.py \
  --cache /path/to/features_3shard.npz \
  --keys l10,dino_patch_std \
  --out results/ablation_summary.json
```

Late fusion (S5/S6) must be regenerated with a dedicated late-fusion script or from
the frozen bundle; the single-key harness above is not sufficient.

## 6. Open gaps

- GenImage cache path/checksum for a cache-backed smoke run: `PENDING_ASSET`.
- S5/S6 GenImage numbers: `PENDING_ASSET`.
- S2 two-shard vs shard-0 discrepancy: unresolved.
- WildFake ablation table (all rows): Nov 22, after the handoff cache is mounted.
- `MODEL_FREEZE.md` is on PR #4, not yet on `main`; update links when it merges.
