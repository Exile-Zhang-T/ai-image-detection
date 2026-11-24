# Building the v2 report

The v2 source is `main_v2.tex` plus:

- `tables_v2.tex` (Table 1 audit, Table 2 routed system, Table 3a modern 5-seed,
  Table 3b target adaptation)
- `figures_v2.tex` (Figure 1 architecture, Figure 2 external failure, Figure 3
  target adaptation)
- `references.bib` (existing keys + Platt, Guo, Ovadia, Geifman–El-Yaniv, Lee,
  Sun, Synthbuster, CIFAKE, OpenFakeTiny)
- `cvpr.sty`
- `figures/fig_system_architecture.pdf`, `figures/fig2_external_failure.pdf`,
  `figures/fig3_target_adaptation.pdf`

## Overleaf / local build

1. Upload the `paper/` directory (or the files above) to a new Overleaf project.
2. Set the main document to `main_v2.tex`.
3. Compile with pdfLaTeX; run BibTeX; compile twice more.
4. Target 6 pages. The draft is ~3,400 words plus 3 figures and 4 tables; expect
   to trim if the compiled body exceeds 6 pages.

## What to trim first

- Section 3 audit detail: keep the table and one paragraph per confound; move the
  rest to supplementary.
- Section 4 baseline/failure detail: keep the per-domain numbers; drop the
  repeated bootstrap CIs if space is tight.
- Section 5 ablations: keep fusion vs CLIP and the modern 5-seed table; compress
  the negative-results list.
- References: keep the new calibration/selective-prediction/OOD entries; the
  audit-only entries can move to supplementary.

## Known status

- No TeX toolchain is installed in the authoring environment, so `main_v2.tex`
  has not been compiled here. Braces and float environments were checked
  statically.
- The title and contribution order are still open decisions for the team.
- `openfake2025dataset` needs the exact dataset-card citation before submission.
