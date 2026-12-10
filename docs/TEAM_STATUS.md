# Team Integration Status

As of **2026-12-10 HKT**. Canonical repository state: `main` (tagged `pre-v5-final` for the frozen presentation package and `report-final` for the final technical report release).

## Merged integration

| Workstream | Branch | PR | State |
|---|---|---|---|
| JT: model freeze, external tests, routed system kernel | `member/jt/model-freeze`, `system/modern-router` | #4, #11, #12 | Merged |
| JT: v5 system-story deck, script, PDF, cue cards | `system/modern-router`, `fix/*`, `docs/script-pdf`, `docs/pre-flight` | #13–#17, #20, #25 | Merged (`pre-v5-final`) |
| JT: five-seed modern branch replication & test runner | `research/modern-5seed`, `chore/ci-tests` | #18, #19 | Merged |
| JT: secondary Synthbuster+ modern-branch check | `research/synthbuster-secondary` | #21 | Merged |
| JT: target-domain adaptation & registered selector | `research/target-adaptation` | #26 | Merged |
| JT: CLIP+DINOv2 local complementarity audit & MoE analysis | `research/moe-gate-v1` | — | Merged |
| JT: final perturbation eval, precision/recall, specialist calibration & 6-page CVPR report | `research/technical-completion`, `docs/report-plan`, `docs/final-report` | #27 | Merged |
| YR: interactive local Detection Lab | `member/yr/interactive-test-system` | integrated directly | Merged (`2ba6cb9`) |
| YR: frozen 450-image CommunityForensics logit fusion | `codex/fusion-validation` | — | Merged |
| LJZ: single-image CLI & method draft | `member/ljz/inference-cli`, `member/ljz/method-implementation-draft` | #7, #8 | Merged |
| LJZ: independent CommunityForensics (1,494 images) & low-FPR validation | `member/ljz/external-transfer-pilot` | #28 | Merged |
| BK: ablation matrix and five-seed S5/S6 comparison | `member/bk/ablation`, `member/bk/final-ablation` | #3, #9 | Merged |
| JC: data provenance, evaluation protocol & `shard_scope` governance | `member/jc/data-manifest`, `member/jc/evaluation-protocol`, `member/jc/shard-scope-governance` | #5, #6, #10 | Merged |

## Verified integration

- `bash scripts/run_tests.sh` passes **167 tests, 2 skipped** under `tests/` (plus 4/4 in `research/ljz-transfer/test_fusion_validation.py` = **171 passed, 2 skipped**).
- `presentation/out/` is untouched relative to `pre-v5-final` (`263588f`).
- Final technical report [`paper/main_v2.pdf`](../paper/main_v2.pdf) compiles cleanly with Tectonic 0.17.0 (**0 warnings**, 6-page CVPR body + Page 7 references), paired with 4-page [`paper/supplementary_v2.pdf`](../paper/supplementary_v2.pdf).
- Final-system perturbation robustness evaluated on JPEG-70, 0.5x downsampling, Gaussian blur, and Gaussian noise (`experiments/system/perturbation_system.json`).
- All 5 team members' code, evaluation artifacts, and PR/branch records are integrated with preserved author history (`--no-ff` merges).

## Explicit boundaries (still in effect)

- Historical GenImage row identity, producer revisions, and clean-checkout full reproduction remain **UNVERIFIED** (Stage A/B remain PARTIAL by design).
- The domain router is a two-domain legacy-vs-modern fingerprint, not an open-set OOD detector.
- Target adaptation, registered-domain selector, and CommunityForensics fusion are research prototypes / target-benchmark adaptations, not production policy changes.
- Raw benchmark images are never redistributed.

## Canonical numeric sources

- `docs/FINAL_RESULTS.md` — paper-safe claims and protocol boundaries.
- `docs/SYSTEM_KERNEL.md` — routed-system contract and held-out evidence.
- `docs/MODERN_BRANCH.md` — modern branch, five-seed spread.
- `docs/SYNTHBUSTER_SECONDARY.md` — secondary external check and limits.
- `docs/TARGET_ADAPTATION.md` — target-domain Platt calibration and selector probe.
- `docs/CLIP_DINO_LOCAL_AUDIT.md` — CLIP+DINOv2 local complementarity audit.
- `research/ljz-transfer/generalization/REPORT.md` & `fusion_validation/REPORT.md` — CommunityForensics evaluations.
- `experiments/system/` — machine-readable reports including `system_eval.json`, `perturbation_system.json`, `specialist_calibration.json`, and `technical_requirements.json`.
