# Ablation Paper v1 Insert (GenImage Shard 0)

Status: revised after JC review, 2026-11-18. Owner: ZHANG, Bingkun [BK].
This is the paper-v1 ablation insert; it is **not** the final WildFake table.
Machine-readable source: `results/ablation_paper_v1.json`.

## Scope

- Data: `repo-2026-10-18`, GenImage shard 0.
- Protocol: `genimage-50-15-35-shard0`; seen generator BigGAN, unseen ADM/GLIDE.
- Seeds: 0-4 (five seeds; mean and std across seeds).
- Preprocessing: canonical 128x128, Lanczos, JPEG quality 90 for every row.
- Evidence: transcribed from `docs/results-2026-10-18.md` sections 4, 12 and 12.1.
  The GenImage cache is absent locally, so every row is `DOCUMENTED-ONLY`.
- **Representation boundary:** S0 and S4 use the historical **projected
  CLIP-global** row (512-d; concat 896-d), not the L10 CLS row. The paper's final
  model uses L10 CLS (768-d), but the five-seed L10 row is not in this table
  because its seed std was not retained. The pooled Nov 9 S0/S4 rows are the L10
  pooled artifact (768/1152-d); they are a different representation and scope and
  are not interchangeable with this table.
- This table does not include S5/S6 late-fusion or the S6 native-vs-canonical
  control. Those belong to the 2026-11-22 final comparison and are not mixed into
  this shard-0 table.

## Table

| ID | Representation | dim | Seen | ADM | GLIDE |
|---|---|---:|---:|---:|---:|
| S0 | CLIP global (projected image_embeds) | 512 | 0.995 ± 0.001 | 0.833 ± 0.018 | 0.928 ± 0.006 |
| S1 | DINO CLS | 384 | 0.995 ± 0.001 | 0.733 ± 0.032 | 0.847 ± 0.012 |
| S2 | DINO patch std | 384 | 0.983 ± 0.002 | 0.788 ± 0.007 | 0.795 ± 0.007 |
| S3 | DINO patch mean | 384 | 0.997 ± 0.001 | 0.749 ± 0.010 | 0.860 ± 0.006 |
| S4 | CLIP global + DINO patch-std concat | 896* | 0.998 ± 0.000 | 0.881 ± 0.006 | 0.925 ± 0.005 |
| S7 | Raw frequency/spectral | 71 | 0.957 ± 0.001 | 0.694 ± 0.007 | 0.918 ± 0.003 |

`*` 896 = 512 projected CLIP + 384 DINO. The historical cache shape was not
retained, so the 896-d width is inferred from the projected representation and
the concat definition; it is not a newly verified cache shape.

**Caption.** GenImage shard 0, 50/15/35 split, five seeds. AUROC mean ± std over
seeds. All rows use canonical 128x128 Lanczos/JPEG-90 preprocessing. S0/S4 use the
historical projected CLIP-global representation, not L10 CLS. The pooled
three-shard estimates are reported separately in the main results table; rows are
not comparable across the two shard scopes.

### LaTeX insert

```latex
\begin{table}[t]
\centering
\small
\caption{GenImage shard 0, 50/15/35 split, five seeds. AUROC mean $\pm$ std over
seeds. All rows use canonical $128\times128$ Lanczos/JPEG-90 preprocessing.
S0/S4 use the historical projected CLIP-global representation, not L10 CLS.
S4's 896-d width is inferred from 512 projected CLIP + 384 DINO because the
historical cache shape was not retained. Pooled three-shard estimates are
reported separately in Table~\ref{tab:main}; rows are not comparable across the
two shard scopes.}
\label{tab:ablation-shard0}
\begin{tabular}{llrccc}
\toprule
ID & Representation & dim & Seen & ADM & GLIDE \\
\midrule
S0 & CLIP global (projected) & 512 & $0.995 \pm 0.001$ & $0.833 \pm 0.018$ & $0.928 \pm 0.006$ \\
S1 & DINO CLS & 384 & $0.995 \pm 0.001$ & $0.733 \pm 0.032$ & $0.847 \pm 0.012$ \\
S2 & DINO patch std & 384 & $0.983 \pm 0.002$ & $0.788 \pm 0.007$ & $0.795 \pm 0.007$ \\
S3 & DINO patch mean & 384 & $0.997 \pm 0.001$ & $0.749 \pm 0.010$ & $0.860 \pm 0.006$ \\
S4 & CLIP global + patch-std concat & 896$^{*}$ & $0.998 \pm 0.000$ & $0.881 \pm 0.006$ & $0.925 \pm 0.005$ \\
S7 & Raw frequency/spectral & 71 & $0.957 \pm 0.001$ & $0.694 \pm 0.007$ & $0.918 \pm 0.003$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Paper text

**Protocol.** We isolate representation and fusion effects on a single GenImage
shard with five seeds, so that every row shares the same split, seed set and
canonical preprocessing. S0 and S4 are the historical projected CLIP-global
representation (512-d; concat 896-d), not the L10 CLS representation used by the
final model. This is deliberately narrower than the pooled three-shard result in
the main table: the shard-0 table is used to compare systems under identical
data, not to estimate pooled performance.

**Results.** Projected CLIP-global is the strongest single branch on both unseen
generators (ADM 0.833, GLIDE 0.928). On ADM, DINO CLS and DINO patch mean are
weaker (0.733 and 0.749), while DINO patch std is stronger (0.788) but still
below CLIP. On GLIDE, DINO patch std is the weakest DINO branch (0.795), below
CLS (0.847) and patch mean (0.860). Concatenating projected CLIP-global with DINO
patch std raises ADM from 0.833 to 0.881 (+0.048) but is essentially neutral on
GLIDE (0.925 vs 0.928, -0.003). The raw frequency/spectral baseline is
competitive on GLIDE (0.918) but clearly weaker on ADM (0.694). These are
descriptive mean ± std values; this shard-0 slice is not a new significance test,
and the pooled paired-bootstrap result remains the basis for the main fusion
claim.

**L10 note.** Section 13 separately reports L10 CLS at 0.854/0.942 and L10
concat at 0.889/0.949. Those are point estimates without retained seed std and
are not mixed into the five-seed table above. The L10 numbers also use a
different representation and width (768/1152-d), so they are not a row-level
replacement for S0/S4.

Do not write that S4 improves both unseen generators on this table: the shard-0
GLIDE difference is flat. The pooled three-shard estimate (+0.013 GLIDE) is a
different scope and should be cited from the main results, not from this table.

## Provenance

| Field | Value |
|---|---|
| `data_id` | `repo-2026-10-18` |
| `protocol` | `genimage-50-15-35-shard0` |
| `condition` | `canonical-128-lanczos-q90` |
| `seed_set` | `[0, 1, 2, 3, 4]` |
| `evidence_status` | `DOCUMENTED-ONLY` |
| S0/S1/S2/S3 source | `docs/results-2026-10-18.md` section 12 (projected CLIP-global for S0) |
| S4 source | `docs/results-2026-10-18.md` section 12.1 (projected CLIP-global concat) |
| S7 source | `docs/results-2026-10-18.md` section 4 (raw spectral) |

S4's original command, cache keys, feature shapes and cross-cache row alignment
are not retained. `alignment` remains `UNVERIFIED`; the numbers are transcribed,
not re-run.

## Integration notes for YR

- Put this table in the Method/Ablation section or appendix; it is one-column,
  six rows, six columns including `dim`.
- Keep the caption's shard-0 and projected-CLIP sentence. The paper's main table
  uses pooled three-shard numbers (CLIP 0.850/0.851; concat 0.877/0.866); do not
  merge the two tables or silently substitute one for the other.
- The figure `paper/figures/fig_ablation_v1.pdf` uses ADM/GLIDE only; Seen is
  saturated at 0.99 and is better left in the table. Its S0/S4 bars are the
  projected CLIP-global rows.
- S5/S6 late-fusion and native-vs-canonical comparison are intentionally omitted
  here; they are the 2026-11-22 final table.
