# Contribution Log

Every member should add a concrete record after each substantive merged pull request.

## Current member records

| Date | Member | Branch / PR | Delivered artifact | Reviewer |
|---|---|---|---|---|
| 2026-11-05 | ZHANG, Jintong [JT] | member/jt/model-freeze / PR #4 | Packaged data module, frozen CLIP+DINO detector, runtime backend, reference fixtures, WildFake handoff, diffusion/LORSO corrections, cache-index alignment and paper-safe result map | LI, Jinzhang |
| 2026-11-11 | lijz0128 [LJZ] | member/ljz/inference-cli / PR #7 | Single-image JPEG/PNG inference CLI, offline CPU integration tests, input validation and usage documentation | Exile-Zhang-T |
| 2026-11-18 | ZHANG, Bingkun [BK] | member/bk/ablation / PR #3 | Ablation matrix/harness, pooled and shard-0 tables, figures, LaTeX insert, representation/provenance audit and checker | BAO, Jiacheng |
| 2026-11-23 | BAO, Jiacheng [JC] | member/jc/data-manifest / PR #5 | Stage A provenance manifest, source metadata, code-to-claim audit, bounded validation and report | Exile-Zhang-T |
| 2026-11-23 | BAO, Jiacheng [JC] | member/jc/evaluation-protocol / PR #6 | Stage B protocol matrix, cache identity contract/auditor, 20 synthetic tests and result-provenance matrix | Exile-Zhang-T |
| 2026-11-23 | lijz0128 [LJZ] | member/ljz/method-implementation-draft / PR #8 | Attributed method and single-image implementation draft for final paper integration | Exile-Zhang-T |
| 2026-11-24 | ZHANG, Jintong [JT] | main / PR #12–#21 | Routed system kernel (modern branch, domain router, temperature calibration, abstain), v5 deck/script/PDF/cue cards, five-seed modern replication, secondary Synthbuster+ check, lightweight test runner | Team review pending |

## Pending branch work (not merged)

2026-11-27 | ZONG, Yiran [YR] | `codex/fusion-validation` | Completion run of the LJZ frozen low-FPR fusion experiment (`research/ljz-transfer`): resumed frozen inference from 275 to 450 images (0 errors), regenerated `fusion_validation/REPORT.md` and `summary.json`, added `fusion_validation/PROGRESS.md` and refreshed `FUSION_EXPERIMENT.md` / `README.md` with the completed numbers; 4/4 protocol tests and the 2,988-decision evidence audit pass; `protocol.json` untouched | Not merged

2026-11-24 | ZONG, Yiran [YR] | `member/yr/interactive-test-system` | Merged into `main` (`2ba6cb9`) by JT | Interactive frozen-model evaluation system: image/batch inference, corruption previews and runs, ROC/calibration/threshold diagnostics, failure analysis, reproducible exports, 16 passing new tests and user guide (`docs/yr-test-system.md`); the reference-score discrepancy is documented in `docs/yr-test-system-verification.md` | Integrated; team review pending

## Audit rules

- Every member must use their own GitHub identity.
- Merge with a merge commit or rebase merge; do not squash away authors.
- A valid contribution has a concrete artifact, test, result table, figure, section or review output.
- Final contribution statements should reference commit or pull-request URLs.

## JC — Stage A — merged PR #5

Status: **PARTIAL** for experimental reproduction. Historical GenImage cache identity and full clean-checkout reproduction remain UNVERIFIED.

- A1: 97b4981a98d050af16e3ca22e38e812f868a362b — dataset/source/shard manifest and eight-source metadata snapshot.
- A2: fd99b0d774a686c755b6886d41bbbedc91a796e5 — baseline-pinned code-to-claim audit, identity requirements and documented cache/leakage risks.
- A3: d6c008e0cde8cbea35f888a25317018e7be569bd — exact bounded validation evidence and Stage A handoff.
- Review correction: 2c47814b571cf40ddaeeb94075aec8d6514d5c18 — adapter/model provenance distinction.
- Integration head: 7c28824ba45d2d5a54fdbe50d32a2b081ee2139e; merged as 7c75913.
- Delivered the data manifest, source metadata snapshot, code audit, validation JSON, Stage A report and plan.
- The record correctly separates current WildFake handoff evidence from unverified historical GenImage provenance.

## JC — Stage B — merged PR #6

Status: **PARTIAL** by design. The checker verifies declared sidecar metadata only and reports feature_bytes_verified=false.

- B1: a69707f937dd3ec8b4cce38649dfc99119378470 — evaluation/source/split/condition protocol matrix.
- B2: 5ba4e0251cc689dac06b8a9d86ea3cf959630701 — strict cache-identity contract, read-only auditor and 20 synthetic CLI tests.
- B3: cd9823ae00662ab8692bd593da77b5dd872773f3 — representation/result provenance, validation evidence and handoff.
- Merged PR #6 as 02f9a15 on 2026-11-23.
- Validation at merge: 20/20 synthetic cache-identity tests, CLI import/help, Python parsing and diff checks. The current main snapshot later passes 42 tests; both optional offline model-integration tests also pass when explicitly enabled.
- Real-cache bytes, full-population identity/leakage, historical provenance and Stage C experiments remain outside this contribution and are not claimed.
