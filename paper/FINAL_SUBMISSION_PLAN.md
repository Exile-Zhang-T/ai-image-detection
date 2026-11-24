# Post-pre execution plan (2026-11-27 → 2026-12-12)

Pre package is frozen at `main = 263588f` (deck wording fix; `cc7ebb5` is the
previous pre commit). Do not modify
`presentation/out/*` during this plan.

## 2026-11-27 — pre

- Run `presentation/PRE_RUN_OF_SHOW.md`; no code/report changes.
- Use the PDF backup if the projector ratio differs.
- No live model demo.

## 2026-11-28 — merge the two draft PRs

Order: **#26 → #27** (verified clean in a local integration branch).

Commands (or merge via the GitHub UI):

```bash
git checkout main
git pull --ff-only
git merge --no-ff research/target-adaptation -m "merge: target adaptation + selector (#26)"
git push
git merge --no-ff docs/report-plan -m "merge: six-page system report (#27)"
git push
```

Verify after each merge:

```bash
.venv/bin/python -m pytest tests -q          # expect 108 passed, 2 skipped
python -c "from pypdf import PdfReader; print(len(PdfReader('paper/main_v2.pdf').pages))"  # 6
```

## 2026-11-29 → 2026-12-02 — decide and clean

- [ ] Choose the report title and contribution order:
  - *From 0.99 to “I Don’t Know”: A Routed, Calibrated System for AI-Generated Image Detection*;
  - or *What a Detector Must Know: Domain Routing, Calibration, and Abstention*.
- [ ] Decide whether target adaptation is a main section or supplementary.
- [ ] Optional: supplementary PDF with the target-adaptation table, full audit
      details, and Synthbuster per-generator table.
- [ ] Confirm author names/order and course code.

## 2026-12-03 → 2026-12-09 — final report

- [ ] Update title/abstract if the decision changes.
- [ ] Recompile with Tectonic (or Overleaf): pdfLaTeX + BibTeX twice.
- [ ] Check 6 pages; no undefined references; no overfull tables.
- [ ] Re-run the claim audit against `docs/FINAL_RESULTS.md` and
      `experiments/system/*.json`.
- [ ] Verify OpenFake citation and all references.
- [ ] Do **not** submit `paper/main.tex` (old audit draft, still has 7–10×).

## 2026-12-10 → 2026-12-11 — submission checks

- [ ] PDF opens on a clean machine; figures/tables legible.
- [ ] Author names/order, course code, title/abstract match the deck.
- [ ] Repo link/artifacts available; no raw-image redistribution.
- [ ] Supplementary (if any) uploaded.
- [ ] Backup PDF on desktop/phone.

## 2026-12-12 — submit

- [ ] Submit the final PDF and source.
- [ ] Tag/record the submitted commit (optional).
- [ ] Archive the pre deck/PDF as-is.

## Guardrails

- The pre deck/PDF is frozen; report edits must not touch `presentation/out/`.
- The system remains a **functional kernel**, not a deployed service.
- Target adaptation/selector are prototypes; label them as such.
- The router is a two-domain fingerprint; do not claim universal OOD.
