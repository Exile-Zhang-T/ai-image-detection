# Final checklist — pre (2026-11-27) and report (2026-12-12)

## Pre package (frozen; `main` = `263588f`; original pre commit `cc7ebb5`)

- [x] Deck: `presentation/out/CV_AI_Image_Detection_Talk_v5.pptx`
      (13 slides; 73 KB) + PDF backup (13 pages, 2.3 MB).
- [x] Printable script: `presentation/out/CV_Team17_Presentation_Script_and_QA_v5.pdf`
      (12 pages; Markdown source 13 pages of sections).
- [x] Cue cards: `presentation/CV_Team17_Cue_Cards_v5.md`.
- [x] Run-of-show: `presentation/PRE_RUN_OF_SHOW.md` (9:40, checkpoints
      3:40 / 5:35 / 7:35 / 9:40).
- [x] Main tests: 88 passed, 2 skipped, 54 subtests.
- [ ] Team rehearsal; time each speaker against the 9:40 budget.
- [ ] Confirm no live demo; use PDF/figures only.
- [ ] Confirm the 7–10× shard-ratio claim is not spoken; use “±0.07 vs ±0.01
      seed” (deck text) or “3–8×” (report).

## Report v2 (draft PR #27; 6 pages compiled)

- [x] `paper/main_v2.pdf` compiles to 6 pages with Tectonic 0.17.0.
- [x] No undefined references; no non-ASCII; tables/figures paired.
- [x] Claim audit: in-domain/external/system/target numbers cross-checked
      against `docs/FINAL_RESULTS.md` and JSON evidence.
- [x] Shard ratio corrected: 7–10× → 3–8× seed variance.
- [x] OpenFakeTiny bibliography entry no longer invents a subtitle.
- [ ] Final title + contribution order.
- [x] Exact OpenFakeTiny citation: Livernoche et al., arXiv:2509.09495 (2025) + Complex Data Lab dataset card.
- [ ] Confirm author names/order and course code.
- [ ] Confirm `paper/main.tex` (old audit draft) is not the submitted file;
      it still contains the 7–10× claim.
- [x] Supplementary created: `paper/supplementary_v2.pdf` (3 pages; target adaptation, selector, modern 5-seed, Synthbuster per-generator, audit table, hashes).
- [ ] PDF metadata + final figure/table placement check.
- [ ] Only submit after a last compile and page-count check.

## Draft PRs after pre

- [ ] Review/merge #26 (target adaptation + selector auto mode; 107 tests).
  - Do not merge before pre.
  - Before merge: add selector artifact hash/version; update
    `docs/SYSTEM_KERNEL.md` with the target-profile/auto-mode route.
- [ ] Review/merge #27 (report) after title/order decision and citation fix.
- [ ] Do not let either PR change the pre deck/PDF.
