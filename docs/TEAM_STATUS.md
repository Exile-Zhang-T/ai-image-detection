# Team Integration Status

As of 2026-11-24 HKT. Canonical repository state: `main` (use `git log -1` for the exact head).

## Merged integration

| Workstream | Branch | PR | State |
|---|---|---|---|
| JT: model freeze, external tests, routed system kernel | `member/jt/model-freeze`, `system/modern-router` | #4, #11, #12 | Merged |
| JT: v5 system-story deck, script, PDF, cue cards | `system/modern-router`, `fix/*`, `docs/script-pdf` | #13-#17, #20 | Merged |
| JT: five-seed modern branch replication | `research/modern-5seed` | #18 | Merged |
| JT: lightweight test runner and dev requirements | `chore/ci-tests` | #19 | Merged |
| JT: secondary Synthbuster+ modern-branch check | `research/synthbuster-secondary` | #21 | Merged |
| YR: local Detection Lab | `member/yr/interactive-test-system` | integrated directly | Merged (`2ba6cb9`) |
| LJ: single-image CLI | `member/ljz/inference-cli` | #7 | Merged |
| BK: ablation matrix and final S5/S6 comparison | `member/bk/final-ablation` | #3, #9 | Merged |
| JC: data provenance | `member/jc/data-manifest` | #5 | Merged |
| JC: evaluation protocol | `member/jc/evaluation-protocol` | #6 | Merged |

## Verified integration

- `bash scripts/run_tests.sh` passes **88 tests, 2 skipped, 54 subtests**;
  the two skips are pretrained-model integration tests that require weights.
- The routed system kernel is on `main`: legacy fusion + modern CLIP branch +
  32x32 specialist + supervised domain router + temperature calibration +
  explicit `abstain`. See `docs/SYSTEM_KERNEL.md`.
- Modern branch is replicated over five seeds: core_test **0.9592 ± 0.0036
  AUROC** and **0.5836 ± 0.0339 TPR@1% FPR**; the production artifact is seed 0
  (**0.9632 / 0.6108**). See `docs/MODERN_BRANCH.md`.
- Secondary Synthbuster+ check: modern ranking **0.8085 AUROC** vs 0.6820
  legacy fusion; the router still sends **97.7%** to legacy and fixed-threshold
  TPR is **1.31%**. Ranking improves; routing/calibration do not transfer. See
  `docs/SYNTHBUSTER_SECONDARY.md`.
- v5 deck, rehearsal script, script PDF, and speaker cue cards are on `main`.
  The deck has 13 slides and native tables/charts; the finalizer reports 0
  layout findings and 0 warnings.
- Stage A and Stage B remain explicitly **PARTIAL/UNVERIFIED** where historical
  GenImage cache identity and clean-checkout reproduction are unavailable.

## Remaining work

- Pre rehearsal: use `presentation/CV_Team17_Presentation_Script_and_QA_v5.md`
  and `presentation/CV_Team17_Cue_Cards_v5.md`.
- Target-domain routing and calibration are the next system gate (rank improvement
  on Synthbuster+ is not captured by the current router/threshold).
- Technical report/paper update: the current paper is still the October
  benchmark-audit draft; the report must follow the system main line.
- GitHub Actions workflow is deferred until a `workflow`-scoped token is
  available; the local `scripts/run_tests.sh` runner is in place.
- PR #10 (JC `shard_scope` governance) remains open and is optional for the pre.
- Historical GenImage row identity, producer revisions, and full reproduction
  remain **UNVERIFIED**. Do not relabel them as reproduced.

## Canonical numeric sources

- `docs/FINAL_RESULTS.md` — paper-safe claims and protocol boundaries.
- `docs/SYSTEM_KERNEL.md` — routed-system contract and held-out evidence.
- `docs/MODERN_BRANCH.md` — modern branch, five-seed spread.
- `docs/SYNTHBUSTER_SECONDARY.md` — secondary external check and limits.
- `experiments/system/` — machine-readable reports.

## Paper handoff

Do not cite the retracted 0.967-0.986 LORSO range; do not call `model_score` a
calibrated probability; do not describe in-distribution metrics as
cross-generator evidence; do not claim universal routing or universal modern
generator coverage.
