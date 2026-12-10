# Building the v2 report (final)

The final v2 source is `main_v2.tex` (with inline float placement for optimal
CVPR pagination; `tablesv2.tex` and `figuresv2.tex` are kept in sync as modular
copies), plus:

- `references.bib` (18 entries including OpenFake and CommunityForensics-Eval)
- `cvpr.sty`, `ieeenat_fullname.bst`
- `figures/fig_system_architecture.pdf`, `figures/fig2_external_failure.pdf`,
  `figures/fig3_target_adaptation.pdf`

## Local / Overleaf build

- Local (Tectonic 0.17.0):
  ```bash
  cd paper
  tectonic -X compile main_v2.tex
  tectonic -X compile supplementary_v2.tex
  ```
- Overleaf: upload `paper/`, set main document to `main_v2.tex`, compile with
  pdfLaTeX + BibTeX twice.

## Build status (2026-12-10)

- `paper/main_v2.pdf`: **7 pages total = 6-page CVPR body + Page 7 References**
  (references excluded from 6-page limit per course guidelines); **0 warnings**.
- `paper/supplementary_v2.pdf`: **4 pages** (detailed backup tables for all
  experiments including final-system perturbations, CommunityForensics, frozen
  fusion, CLIP--DINOv2 local complementarity audit, and specialist calibration).
- Do **not** submit `paper/main.tex` (old October audit draft).
