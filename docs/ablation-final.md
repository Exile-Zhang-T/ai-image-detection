# Final Ablation Status (2026-11-22 Freeze)

Status: **COMPLETE**. Owner: ZHANG, Bingkun [BK].
Generated: 2026-11-21. Machine-readable sources:
`results/ablation_final.json` (panels A-C) and
`results/ablation_s5_s6_final.json` (five-seed S5/S6 detail).

This is the 11/22 handoff. Panel A is the final controlled GenImage comparison.
Panel B is the completed five-seed WildFake S5/S6 comparison. Panel C is the
separate F1 native-vs-canonical fusion control. The panels use different data and
protocols and must not be compared.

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

## Panel B — WildFake S5/S6 (five-seed, complete)

Data: `research-handoff-wildfake-30k`. Protocol: `wildfake-70-15-15`, seeds 0-4,
stratified by `group x condition`. Condition: CLIP canonical 128/Lanczos/q90;
S5 uses the native DINO mean, S6 the canonical DINO mean. Evidence:
`REPRODUCED-FROM-CACHE`. This is in-distribution, not LOGO and not cross-dataset.

| ID | System | Val AUROC | Test AUROC | Test TPR@1% FPR |
|---|---|---:|---:|---:|
| S5 | CLIP L10 + native DINO mean, 50:50 | 0.9768 ± 0.0011 | 0.9768 ± 0.0025 | 0.6760 ± 0.0364 |
| S6 | CLIP L10 + canonical DINO mean, 50:50 | 0.9711 ± 0.0013 | 0.9707 ± 0.0029 | 0.5607 ± 0.0520 |

**What the five seeds mean.** These are `REFIT-PER-SEED` numbers: each seed
refits the CLIP probe and the DINO probe and reselects `C` on its own validation
split. The frozen seed-0 artifact remains the deployment reference and is not
replaced by this table.

**S6 − S5.** Test AUROC: **−0.0061 ± 0.0007** (per-seed deltas are all negative).
Test TPR@1% FPR: **−0.1152** (0.5607 vs 0.6760). Canonicalising the DINO branch
therefore hurts the frozen CLIP-only + DINO-mean system on both ranking and the
low-FPR operating point.

**Seed-0 reproduction.** At the frozen `C` values (CLIP 0.01, DINO 1.0), seed 0
reproduces the frozen report: CLIP val 0.9701, DINO-native val 0.9598, S5 val
0.9785, S5 test 0.9761, S5 TPR@1% 0.6837. Re-running the probe today gives
0.9701 / 0.9598 / 0.9785 / 0.9761 / 0.6823 at the same selected `C`. AUROCs are
within 5e-4 and TPR within 5e-3; the residual is the current sklearn build, not a
data or split change. The exact values and tolerance are in
`results/ablation_s5_s6_final.json`.

**Answer.** S6 is worse than S5 on all five seeds. The direction agrees with the
F1 canonicalisation loss in Panel C, but the base system and protocol differ, so
the magnitudes are not comparable.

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
- Panel B: WildFake S5/S6, five seeds, group x condition 70/15/15, mean ± std.
- Panel C: F1 native-vs-canonical fusion comparison, 26-generator LOGO, five
  seeds, mean ± std.
- S5 frozen deployment metric on the declared seed-0 split.

Not claimed:

- LOGO or cross-dataset generalization from Panel B; it is in-distribution.
- A cross-panel delta between GenImage, S5/S6, and F1.
- The five-seed S5 mean as the frozen deployment result; the deployment artifact
  is the seed-0 model.
- Any use of `wildfake_native_vs_canon_mean.json` as S5/S6: its `clip` key is
  CLIP+patch-std concat and its fusion is not the frozen CLIP-only + DINO-mean
  model.

## Figure

- [paper/figures/fig_ablation_final.pdf](../paper/figures/fig_ablation_final.pdf)
  is the GenImage controlled panel (ADM/GLIDE, error bars).
- [paper/figures/fig_s5_s6_final.pdf](../paper/figures/fig_s5_s6_final.pdf)
  is the five-seed S5 vs S6 WildFake comparison (test AUROC, mean ± std, seed
  points). It does not plot Panel A or the S4-based F1 control.

## Cache verification and reproduction

The three private feature caches were verified against the handoff README before
evaluation:

| File | Rows | SHA-256 |
|---|---:|---|
| `wildfake_features.npz` | 30,000 | `e77d55a50a8308f1bf6c469c2f608c96da27a7c6110000154243fda354831089` |
| `wildfake_patch_features_corrected.npz` | 30,000 | `6946d17ea99b8a7218a54fa64ea41e260db480abd76d68663fb0d029811f15e7` |
| `wildfake_dino_canon_mean.npz` | 30,000 | `0460137a2d0e4e204f42acc022d82de82fd7eac02594c63c702ef58b3e87cb48` |

All rows are aligned by `index == arange(30000)`; `y`, `group`, and `condition`
match across the three caches; all feature values are finite. The caches are not
committed.

Reproduce:

```powershell
D:\Python\python.exe research/wildfake/scripts/eval_s5_s6_final.py --seeds 5
D:\Python\python.exe scripts/make_s5_s6_figure.py
```

## 11/22 acceptance checklist

- [x] Same split/seed within Panel A.
- [x] Mean ± std for Panel A.
- [x] Fusion vs single-branch answer for Panel A.
- [x] F1 fusion vs canonical comparison (Panel C, five seeds, mean ± std).
- [x] S5 frozen metric documented.
- [x] S6 canonical fusion in the frozen S5/S6 sense.
- [x] Five-seed WildFake S5/S6 comparison.
- [x] Seed-0 reproduction against the frozen report (same selected `C`).
- [x] No GenImage/WildFake/F1 mixing.
- [x] Pending cells removed; all reported cells are measured.
