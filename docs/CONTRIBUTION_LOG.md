# Contribution Log

Every member records concrete deliverables tied to merged pull requests or branches.

## Current member records (all merged into `main`)

| Date | Member | Branch / PR | Delivered artifact | Reviewer |
|---|---|---|---|---|
| 2026-11-05 | ZHANG, Jintong [JT] | `member/jt/model-freeze` / PR #4 | Packaged data module, frozen CLIP+DINO detector, runtime backend, reference fixtures, WildFake handoff, diffusion/LORSO corrections, cache-index alignment and paper-safe result map | LI, Jinzhang |
| 2026-11-11 | LI, Jinzhang [LJZ] | `member/ljz/inference-cli` / PR #7 | Single-image JPEG/PNG inference CLI, offline CPU integration tests, input validation and usage documentation | ZHANG, Jintong |
| 2026-11-18 | ZHANG, Bingkun [BK] | `member/bk/ablation` / PR #3 | Ablation matrix/harness, pooled and shard-0 tables, figures, LaTeX insert, representation/provenance audit and checker | BAO, Jiacheng |
| 2026-11-21 | ZHANG, Bingkun [BK] | `member/bk/final-ablation` / PR #9 | Five-seed S5/S6 native-vs-canonical DINO ablation, checker (`scripts/check_ablation_final.py`) and figure (`paper/figures/fig_s5_s6_final.pdf`) | ZHANG, Jintong |
| 2026-11-23 | BAO, Jiacheng [JC] | `member/jc/data-manifest` / PR #5 | Stage A provenance manifest, source metadata, code-to-claim audit, bounded validation and report | ZHANG, Jintong |
| 2026-11-23 | BAO, Jiacheng [JC] | `member/jc/evaluation-protocol` / PR #6 | Stage B protocol matrix, cache identity contract/auditor, 20 synthetic tests and result-provenance matrix | ZHANG, Jintong |
| 2026-11-23 | BAO, Jiacheng [JC] | `member/jc/shard-scope-governance` / PR #10 | Optional population `shard_scope` governance specification across Stage B audit and provenance docs | ZHANG, Jintong |
| 2026-11-23 | LI, Jinzhang [LJZ] | `member/ljz/method-implementation-draft` / PR #8 | Attributed method and single-image implementation draft for final paper integration | ZHANG, Jintong |
| 2026-11-24 | ZONG, Yiran [YR] | `member/yr/interactive-test-system` (`2ba6cb9`) | Interactive local Detection Lab: image/batch inference, corruption previews/runs, ROC/calibration/threshold diagnostics, failure analysis, reproducible exports, 16 unit tests and guide (`docs/yr-test-system.md`) | ZHANG, Jintong |
| 2026-11-24 | ZHANG, Jintong [JT] | `main` / PR #11–#25 | Independent external tests, routed system kernel (modern branch, domain router, calibration, abstain), v5 deck/script/PDF/cue cards, 5-seed modern replication, secondary Synthbuster+ check, test runner | Team |
| 2026-11-24 | ZHANG, Jintong [JT] | `research/target-adaptation` / PR #26 | Target-domain branch selection + Platt calibration + registered-domain selector auto mode and 12 unit tests | Team |
| 2026-11-24 | LI, Jinzhang [LJZ] | `member/ljz/external-transfer-pilot` / PR #28 | Independent CommunityForensics-Eval (1,494 images) generalization test, low-FPR TargetProfile validation, 6-issue review response, and offline verification scripts | ZHANG, Jintong |
| 2026-11-27 | ZONG, Yiran [YR] | `codex/fusion-validation` | Frozen low-FPR fusion validation on 450 fresh CommunityForensics images (`logit50_conservative`: 33.08% TPR @ 1.09% FPR, +9.77 pp vs. PR #28), 4/4 protocol tests and Windows portability fixes | ZHANG, Jintong |
| 2026-12-03 | ZHANG, Jintong [JT] | `research/moe-gate-v1` | CLIP+DINOv2 local complementarity audit (WildFake 5-seed + 6 frozen external tests), MoE gate evaluation module (`src/aidetect/moe/`), and 58 unit tests | Team |
| 2026-12-10 | ZHANG, Jintong [JT] | `docs/final-report` (integrating PR #27 & `research/technical-completion`) | Final-system perturbation evaluation (`experiments/system/perturbation_system.json`), Precision/Recall/F1 metrics, 32×32 specialist temperature calibration, final 6-page CVPR technical report (`paper/main_v2.pdf`) + 4-page supplement (`paper/supplementary_v2.pdf`) | Team |

## Audit rules

- Every member uses their own GitHub identity.
- All merges preserve author history via `--no-ff` merge commits (no squashing).
- Every valid contribution has a concrete artifact, test, result table, figure, section, or review output.
- Final contribution statements match Table 4 of `paper/main_v2.pdf`.

## JC — Stage A — merged PR #5

Status: **PARTIAL** for experimental reproduction. Historical GenImage cache identity and full clean-checkout reproduction remain UNVERIFIED.

- A1: `97b4981a98d050af16e3ca22e38e812f868a362b` — dataset/source/shard manifest and eight-source metadata snapshot.
- A2: `fd99b0d774a686c755b6886d41bbbedc91a796e5` — baseline-pinned code-to-claim audit, identity requirements and documented cache/leakage risks.
- A3: `d6c008e0cde8cbea35f888a25317018e7be569bd` — exact bounded validation evidence and Stage A handoff.
- Review correction: `2c47814b571cf40ddaeeb94075aec8d6514d5c18` — adapter/model provenance distinction.
- Integration head: `7c28824ba45d2d5a54fdbe50d32a2b081ee2139e`; merged as `7c75913`.

## JC — Stage B — merged PR #6 (+ PR #10)

Status: **PARTIAL** by design. The checker verifies declared sidecar metadata only and reports `feature_bytes_verified=false`.

- B1: `a69707f937dd3ec8b4cce38649dfc99119378470` — evaluation/source/split/condition protocol matrix.
- B2: `5ba4e0251cc689dac06b8a9d86ea3cf959630701` — strict cache-identity contract, read-only auditor and 20 synthetic CLI tests.
- B3: `cd9823ae00662ab8692bd593da77b5dd872773f3` — representation/result provenance, validation evidence and handoff.
- Merged PR #6 as `02f9a15` on 2026-11-23; optional `shard_scope` governance (PR #10) merged into final release on 2026-12-10.
- Real-cache bytes, full-population identity/leakage, historical provenance and Stage C experiments remain outside this contribution and are not claimed.
