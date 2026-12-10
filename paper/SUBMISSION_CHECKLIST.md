# Final checklist — pre (2026-11-27) and report (2026-12-12)

## Pre package (frozen; `main` = `263588f`; original pre commit `cc7ebb5`)

- [x] Deck: `presentation/out/CV_AI_Image_Detection_Talk_v5.pptx`
      (13 slides; 73 KB) + PDF backup (13 pages, 2.3 MB).
- [x] Printable script: `presentation/out/CV_Team17_Presentation_Script_and_QA_v5.pdf`.
- [x] Cue cards: `presentation/CV_Team17_Cue_Cards_v5.md`.
- [x] Run-of-show: `presentation/PRE_RUN_OF_SHOW.md`.
- [x] Guardrail verified: `presentation/out/` has zero diff vs `main`.

## Report v2 final (branch `docs/final-report`; 6-page body + Page 7 references)

- [x] `paper/main_v2.pdf` compiles cleanly with Tectonic 0.17.0: **0 warnings**,
      **6-page CVPR body + Page 7 references** (references excluded from the
      6-page count per MAIE5421/ARIN5201 guidelines).
- [x] Mandatory course rubric items included:
      - Team member names and responsibilities (Table 4).
      - Project timeline with milestones (Table 5).
      - Methodology & technical approach (Sections 3--4, Figure 1).
      - Experimental results & analysis incl. Precision/Recall/F1 (Table 2),
        external failure map (Figure 2), target adaptation (Figure 3),
        independent CommunityForensics + frozen logit fusion, final-system
        perturbation robustness (Table 3), and CLIP--DINOv2 local
        complementarity audit.
      - Conclusion and 18 references (Section 7 + Page 7).
- [x] All figures and tables cited in text (`Figure 1`, `Figure 2`, `Figure 3`,
      `Table 1`--`Table 5`); Figure 3 labels de-overlapped; zero overfull boxes.
- [x] Claim audit verified against `docs/FINAL_RESULTS.md`,
      `experiments/system/system_eval.json`,
      `experiments/system/perturbation_system.json`,
      `experiments/system/specialist_calibration.json`,
      `experiments/system/technical_requirements.json`, PR #28,
      `codex/fusion-validation`, and `research/moe-gate-v1`.
- [x] Supplementary updated and compiled: `paper/supplementary_v2.pdf` (4 pages;
      target adaptation, selector, modern 5-seed, Synthbuster per-generator,
      full perturbation table, CommunityForensics & fusion tables, CLIP--DINOv2
      audit tables, specialist calibration, audit confounds, SHA-256 hashes).
- [x] Confirm `paper/main.tex` (old October audit draft) is NOT the submitted
      file; submit `paper/main_v2.pdf` (and `paper/supplementary_v2.pdf` if
      optional supplement upload is enabled).
- [x] Final integrated test suite passes: **167 passed, 2 skipped** in `tests/` (plus 4/4 in `research/ljz-transfer/test_fusion_validation.py` = 171 passed).
- [x] `README.md`, `docs/CONTRIBUTION_LOG.md`, and `docs/TEAM_STATUS.md` updated and aligned with `paper/main_v2.pdf`.
- [ ] Final team review of title/author order before Canvas upload on 2026-12-12.
