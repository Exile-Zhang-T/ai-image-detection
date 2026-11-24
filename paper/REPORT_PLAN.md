# System Paper Rewrite Plan (6 pages, due 2026-12-12)

Status: planning document for the final report. The current `paper/main.tex`
is the 2026-10-18 benchmark-audit draft; it predates the freeze, external tests,
routed system, 5-seed modern branch, and target adaptation. This plan replaces
the audit-first narrative with a **system construction and optimization** main
line. The audit becomes the motivation, not the endpoint.

## Working title

**From 0.99 to “I Don’t Know”: A Routed, Calibrated System for AI-Generated
Image Detection**

Alternative: *What a Detector Must Know: Domain Routing, Calibration, and
Abstention for AI-Image Detection.*

## One-sentence thesis

A high AUROC is not deployment readiness: a detector must know which domain it
is in, return a calibrated risk, and abstain outside its evidence; we build and
evaluate that system end to end.

## Contributions (order in the paper)

1. **A quantified benchmark audit** showing that container/resolution,
   resampling, real-domain pairing, and shard variance can move AUROC by
   0.07–0.51, more than typical model gains.
2. **A reproducible frozen baseline** (CLIP L10 + DINOv2 mean, 50:50 fusion)
   with a pinned artifact, low-FPR metrics, and negative controls; in-domain
   AUROC 0.9761 / TPR@1% 0.6837.
3. **An external failure diagnosis** on CIFAKE (0.579 AUROC / 2.65% TPR@1%),
   Synthbuster+ (0.682 / 11.35%), and OpenFakeTiny 2025–2026 (0.847 / 39.08%),
   plus a 32×32 control that collapses in-domain AUROC.
4. **A routed system**: 32×32 specialist (0.995 / 90.22%), modern-generator
   branch (5-seed 0.9592 ± 0.0036 / 0.5836 ± 0.0339; seed-0 artifact 0.9632 /
   0.6108), legacy-vs-modern router (domain AUROC 0.9985; 2.31% abstain), and a
   fail-closed decision contract.
5. **A target-domain adaptation prototype**: branch selection + Platt
   calibration + target-FPR threshold (Synthbuster+ held-out-generator: 41.1%
   TPR at 4.0% FPR at a 5% target), plus a registered-domain selector probe
   (63.7% target match at 0.9 with 1.3% WildFake false target).

## Page budget (6 pages incl. references and figures)

| Part | Pages | Content |
|---|---:|---|
| Abstract + Introduction | 0.85 | Product question; 0.99 illusion; contributions |
| Related work | 0.45 | CLIP/DINO linear probing; benchmark audits; calibration; selective prediction; OOD/domain shift |
| What the benchmark measures | 0.65 | Four confounds; one table + one figure; negative controls; link to system requirements |
| System design | 1.45 | Evaluation contract; frozen baseline; failure boundaries; 32px specialist; modern branch; router; calibration/abstain; Figure 1 |
| Evaluation | 1.35 | Per-domain system table; modern 5-seed; Synthbuster secondary; coverage/abstain; Table 2 |
| Target adaptation | 0.55 | Method; operating curve; selector probe; Table 3/Figure 3 |
| Lessons, limitations, ethics | 0.45 | Five lessons; dual-use; licenses; claim boundary |
| Conclusion + references | 0.25 + 0.55 | One paragraph; new refs |
| **Total** | **6.0** | Figures/tables share space; trim audit detail if needed |

## Figure and table plan

### Figure 1 — System architecture (new)
`paper/figures/fig_system_architecture.png` (already generated).
Input → validation/features → router → legacy/modern → calibration/decision;
32px specialist; optional registered target profile; abstain band.
Caption: “A ranked score is only one output; the system routes, calibrates, and
abstains.”

### Figure 2 — External failure (new)
Three-panel bar chart:
- CIFAKE, Synthbuster+, OpenFake core_test: legacy AUROC and TPR@1%;
- per-generator same-content win for FLUX.1-dev / Imagen 3 / SD3 / DALL-E 3;
- score saturation (real/fake median).
Can be built from `experiments/external/*.json` and
`experiments/system/synthbuster_modern_eval.json`.

### Figure 3 — Target adaptation operating curve (new)
TPR vs achieved FPR for target FPR 1%/5%/10% on the held-out-generator split,
with the default router and oracle as reference points. Source:
`experiments/system/synthbuster_target_adaptation.json`.

### Table 1 — Benchmark confounds (compressed from current paper)
Columns: confound, controlled change, measured effect.

### Table 2 — Routed system (new)
Domains: WildFake legacy, OpenFake 2025–26, Reddit, CIFAKE 32×32.
Columns: route, branch AUROC, branch TPR@1%, coverage, TPR@thr, FPR@thr.
Source: `experiments/system/system_eval.json` and specialist report.

### Table 3 — Modern branch and target adaptation (new)
5-seed mean ± SD; seed-0 artifact; Synthbuster secondary; target adaptation at
1%/5%/10% FPR. Source: `openfake_modern_branch_5seed.json`,
`synthbuster_modern_eval.json`, `synthbuster_target_adaptation.json`.

Optional Table 4 (text instead if space): selector probe at thresholds 0.5/0.9.

## Section-by-section notes

### Abstract
Start with the system problem, not the audit. Report in-domain 0.976, external
0.579/0.682, routed system (0.963 modern, 0.995 32px, 2.31% abstain), target
adaptation (41.1% TPR at 4.0% FPR at 5% target), and the one-sentence lesson.
No “universal detector” language.

### 1. Introduction
- The product decision: AI / real / abstain; cost of false positives/negatives.
- Why a single score is insufficient; the 0.99 illusion.
- Contributions list (above).
- Figure 1 can appear at the top of page 2.

### 2. Related work
- Frozen representation linear probing: CLIP, DINOv2, UniversalFakeDetect.
- Benchmarks and audits: GenImage, CNNDetection, Synthbuster, CIFAKE, OpenFake.
- Calibration: temperature scaling (Guo et al. 2017), Platt scaling.
- Selective prediction: Geifman & El-Yaniv 2017; coverage–risk.
- OOD/domain shift: Mahalanobis (Lee et al. 2018), kNN (Sun et al. 2022);
  our router is a supervised domain fingerprint, not universal OOD.
- Position: not a new backbone; a system-level integration with explicit
  boundaries.

### 3. What the benchmark measures
Compress current Sections 3–4:
- Container/resolution (GLIDE 0.999→0.920; Table 1).
- Resampling (ADM 0.657→0.855).
- Real-domain pairing (CLIP 0.913→0.407).
- Shard variance (±0.07 vs ±0.01 seed).
- One figure (reuse `fig1_preprocessing_grid` or a compact new panel).
- Negative controls: label shuffle 0.494; real-vs-real 0.481.
- End with the requirement: an evaluation contract + per-domain reporting.

### 4. System design
- Evaluation contract (pinned revisions, disjoint splits, TPR@1%, bootstrap,
  negative controls, per-domain reporting).
- Frozen baseline (CLIP L10 + DINO mean; 0.9761/0.6837; artifact hash).
- External failure boundaries (CIFAKE/Synthbuster/OpenFake; Figure 2).
- 32px specialist (0.584→0.995; 2.7→90.2; 378 duplicates; route).
- Modern branch (2,500 images; 80/20 fit/cal; 5-fold C; Platt/temperature;
  5-seed; new-family 0.9084 vs seen 0.9654; legacy collapse 0.655).
- Router (legacy vs modern; domain AUROC 0.9985; 2.31% abstain; ±1 logit;
  fail-closed).
- Decision contract: ai/real/abstain, calibrated probability, version/evidence.
- Figure 1.

### 5. Evaluation
- Table 2: per-domain system results with coverage and fixed-threshold metrics.
- Modern branch 5-seed and Synthbuster secondary (Table 3): ranking improves
  0.682→0.809 but router sends 97.7% legacy; fixed-threshold TPR 1.31%.
- Ablations: legacy fusion vs CLIP; S5/S6 five-seed; router branch selection.
- Negative controls and uncertainty.
- Emphasize: different protocols are not comparable; report coverage.

### 6. Target adaptation
- Method: select branch by target AUROC; Platt calibration; threshold at target
  FPR; content-disjoint splits; held-out-generator split.
- Figure 3/Table 3: 1% target is too conservative with 100 reals (13.0% TPR at
  0% FPR); 5% target gives 41.1% TPR at 4.0% FPR, above default legacy 34.1% at
  10% FPR; oracle 28.6% at 1%.
- Selector probe: 3-class registered-domain selector; 63.7% target match at
  0.9 with 1.3% WildFake false; 83.3%/4.5% at 0.5; not open-set OOD.
- Claim: registered-domain adaptation is promising; automatic open-set domain
  detection remains open.

### 7. Lessons and limitations
Five lessons (mirror the pre deck):
1. Benchmark construction can dominate the result.
2. Domain shift is the real problem; AUROC is not deployment readiness.
3. Data coverage beats architecture.
4. A strong branch can collapse elsewhere; routing/abstention is first-class.
5. Calibration and routing are domain-specific.
Limitations: router two-domain fingerprint; Synthbuster secondary; 100 target
reals; no production service/monitoring; historical GenImage provenance
UNVERIFIED; licenses.

### 8. Conclusion
One paragraph: the system knows its domain, reports calibrated risk, and
abstains; the next gates are target adaptation and monitoring.

## Reference additions (BibTeX)

Add:
- Platt 1999 (probabilistic outputs for SVMs).
- Guo et al. 2017 (calibration of neural networks).
- Geifman & El-Yaniv 2017 (selective classification).
- Lee et al. 2018 (Mahalanobis OOD).
- Sun et al. 2022 (kNN OOD).
- Bammey 2024 (Synthbuster).
- Bird & Lotfi 2024 (CIFAKE).
- Livernoche et al. (2025), OpenFake (arXiv:2509.09495) and Complex Data Lab
  OpenFakeTiny dataset card.
- Keep GenImage, CNNDetection, UniversalFakeDetect, CLIP, DINOv2.

## What to cut from the current paper

Keep as one compressed section:
- container/resolution, resampling, real-domain pairing, shard variance.

Move to supplementary or omit from the 6-page version:
- layer-wise transfer figure, PCA sweep, direction-geometry stability,
  content-subspace table, native spectral table, detailed per-shard tables,
  diffusion-prior residual, full ablation matrix.
- Keep only the one-line negative results if space permits.

## Work schedule

| Date | Work |
|---|---|
| Nov 28–30 | New abstract/intro; Related work; figure 1 final; table sources frozen |
| Dec 1–4 | Compress audit; write System design; figure 2 |
| Dec 5–7 | Evaluation + target adaptation; figure 3; tables 2–3 |
| Dec 8–9 | Lessons/limitations/references; first full compile |
| Dec 10–11 | Page-limit trimming; claim audit vs FINAL_RESULTS; proofread |
| Dec 12 | Submit |

## LaTeX assets (ready)

- `paper/tablesv2.tex` — Table 1 audit, Table 2 routed system, Table 3a modern
  5-seed, Table 3b target adaptation.
- `paper/figuresv2.tex` — Figure blocks for architecture, external failure, and
  target adaptation curves.
- `paper/references.bib` — appended Platt, Guo, Ovadia, Geifman–El-Yaniv, Lee,
  Sun, Synthbuster, CIFAKE, and OpenFakeTiny entries; existing keys unchanged.
- Figure PDFs: `fig_system_architecture.pdf`, `fig2_external_failure.pdf`,
  `fig3_target_adaptation.pdf`.
- Remaining: assemble `main_v2.tex` after the title/contribution decision, then
  compile on a TeX machine (no TeX toolchain in this environment) and trim to
  6 pages.

## Risks / decisions

- **6-page limit:** the audit must be compressed; target adaptation may become a
  short subsection or future work if space is tight.
- **Prototype status:** target adaptation/selector are prototypes; label them
  clearly, do not present as production.
- **Secondary Synthbuster:** already inspected; label as secondary, not an
  untouched benchmark.
- **Numbers:** use `docs/FINAL_RESULTS.md` + `experiments/system/*.json` as the
  only sources; do not mix seed-0 and 5-seed values without labels.
- **Title/contribution order:** decide with the team before writing the intro.
