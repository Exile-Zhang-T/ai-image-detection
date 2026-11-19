# Final Ablation Status (2026-11-22 Freeze)

Status: **F1-COMPLETE / S5-S6-PENDING**. Owner: ZHANG, Bingkun [BK].
Generated: 2026-11-19. Machine-readable source: `results/ablation_final.json`.

This is the 11/22 handoff. Panel A is the final controlled GenImage comparison.
Panel B reports the frozen WildFake model and the remaining S6 gap. Panel C is the
complete native-vs-canonical fusion comparison for the 26-generator F1 control.
The panels use different data and protocols and must not be compared.

## Panel A — GenImage shard 0 (final controlled)

Data: `repo-2026-10-18`, shard 0. Protocol: `genimage-50-15-35-shard0`.
Seeds: 0-4. Condition: canonical 128/Lanczos/q90. Evidence: `DOCUMENTED-ONLY`.

| ID | Representation | dim | Seen | ADM | GLIDE |
|---|---|---:|---:|---:|---:|
| S0 | CLIP global (projected image_embeds) | 512 | 0.995 ± 0.001 | 0.833 ± 0.018 | 0.928 ± 0.006 |
| S1 | DINO CLS | 384 | 0.995 ± 0.001 | 0.733 ± 0.032 | 0.847 ± 0.012 |
| S2 | DINO patch std | 384 | 0.983 ± 0.002 | 0.788 ± 0.007 | 0.795 ± 0.007 |
| S3 | DINO patch mean | 384 | 0.997 ± 0.001 | 0.749 ± 0.010 | 0.860 ± 0.006 |
| S4 | CLIP global + DINO patch-std concat | 896* | 0.998 ± 0.000 | 0.881 ± 0.006 | 0.925 ± 0.005 |
| S7 | Raw frequency/spectral | 71 | 0.957 ± 0.001 | 0.694 ± 0.007 | 0.918 ± 0.003 |

`*` 896 = 512 projected CLIP + 384 DINO; historical cache shape not retained, so
the width is inferred. S4 `alignment: UNVERIFIED`.

**Answer.** Projected CLIP-global is the strongest single branch on both unseen
generators. S4 raises ADM by +0.048 over S0 but is neutral on GLIDE (-0.003). The
GenImage fusion gain is therefore ADM-specific on shard 0; the pooled three-shard
estimate (+0.013 GLIDE) is a different scope.

## Panel B — WildFake final model

Data: `research-handoff-wildfake-30k`. Protocol: `wildfake-70-15-15`, seed 0.
Condition: CLIP canonical 128/Lanczos/q90; DINO native. This is in-distribution,
not LOGO and not five-seed.

| ID | System | Val AUROC | Test AUROC | Test TPR@1% FPR | Status |
|---|---|---:|---:|---:|---|
| S5 | CLIP L10 + DINO mean late fusion | 0.9785 | 0.9761 | 0.6837 | `FROZEN-SINGLE-SPLIT` |
| S6 | Canonicalised fusion | — | — | — | `PENDING_ASSET` |

**S5** is the frozen model documented in `docs/MODEL_FREEZE.md`; threshold
`0.8605600703803945`. It is one frozen split (seed 0), so there is no seed std and
no five-seed comparison.

**S6** is still `PENDING_ASSET`: the canonical DINO mean cache
(`wildfake_dino_canon_mean.npz`) is not available locally and its historical index
base is not confirmed. No S6 number is reported, and the final
fusion-vs-canonical comparison is therefore **incomplete**.

## Panel C — Fusion vs canonical, F1 control (complete)

Source: `research/wildfake/results/wildfake_native_vs_canon_mean.json`.
Protocol: 26-generator strict leave-one-generator-out, seeds 0-4, macro AUROC.
Base system **F1**: CLIP L10 + DINO patch-std concat, then 50:50 late fusion with
DINO mean. **This is not the frozen S5/S6 CLIP-only model.**

| ID | Fusion branch | all-real macro | matched-real macro |
|---|---|---:|---:|
| F1-native | S4 concat + DINO mean native | 0.9506 ± 0.0030 | 0.9255 ± 0.0049 |
| F1-canonical | S4 concat + DINO mean canonical | 0.9435 ± 0.0033 | 0.9079 ± 0.0062 |
| Δ (canonical − native) | | **−0.0071** | **−0.0176** |

**Answer.** For F1, canonicalising the DINO branch lowers fusion performance on
both real protocols: −0.0071 all-real and −0.0176 matched-real. This supports the
native DINO choice for the fusion system, but it does **not** establish the
frozen S5/S6 numbers, because the base feature and protocol differ.

## What is final, what is not

Final:

- Panel A: GenImage controlled representation comparison, shard 0, five seeds,
  mean ± std.
- Panel C: F1 native-vs-canonical fusion comparison, 26-generator LOGO, five
  seeds, mean ± std.
- S5: frozen deployment metric on the declared 70/15/15 split.

Not final / not claimed:

- S6 canonical fusion in the frozen S5/S6 sense: `PENDING_ASSET`.
- A five-seed WildFake S5/S6 comparison.
- Any cross-panel delta between GenImage and WildFake/F1.
- Any use of `wildfake_native_vs_canon_mean.json` as S5/S6: its `clip` key is
  CLIP+patch-std concat and its fusion is not the frozen CLIP-only + DINO-mean
  model.

## Figure

[paper/figures/fig_ablation_final.pdf](../paper/figures/fig_ablation_final.pdf)
is the GenImage controlled panel (ADM/GLIDE, error bars). It does not plot S5/S6
or F1; those are table-only because S5 has no seed std, frozen S6 is pending, and
F1 uses a different data/protocol.

## 11/22 acceptance checklist

- [x] Same split/seed within Panel A.
- [x] Mean ± std for Panel A.
- [x] Fusion vs single-branch answer for Panel A.
- [x] F1 fusion vs canonical comparison (Panel C, five seeds, mean ± std).
- [x] S5 frozen metric documented.
- [ ] S6 canonical fusion in the frozen S5/S6 sense.
- [ ] Five-seed WildFake S5/S6 comparison.
- [x] No GenImage/WildFake/F1 mixing.
- [x] Pending cells marked, not estimated.

## If S6 cache becomes available

Run the true five-seed 70/15/15 comparison:

1. Load `wildfake_features.npz` (CLIP L10) and
   `wildfake_dino_canon_mean.npz` (canonical DINO mean).
2. Build S5 = CLIP-only probe + native DINO mean probe, 50:50.
3. Build S6 = CLIP-only probe + canonical DINO mean probe, 50:50.
4. Use seeds 0-4 and the frozen 70/15/15 split.
5. Report mean ± std and update Panel B; do not reuse the S4-based
   `native_vs_canon` JSON.

Until then, Panel B is a status report, not a completed fusion/canonical
comparison.
