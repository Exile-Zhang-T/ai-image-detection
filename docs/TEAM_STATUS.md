# Team Integration Status

As of 2026-11-23 HKT.

## Merged integration

| Workstream | Branch | PR | State |
|---|---|---|---|
| JT: model freeze, evaluation, handoff | `member/jt/model-freeze` | #4 | Merged |
| LJ: single-image CLI | `member/ljz/inference-cli` | #7 | Merged |
| BK: ablation matrix and final S5/S6 comparison | `member/bk/final-ablation` | #3, #9 | Merged |
| JC: data provenance | `member/jc/data-manifest` | #5 | Merged |
| JC: evaluation protocol | `member/jc/evaluation-protocol` | #6 | Merged after formal review |

## Verified integration

- The frozen model and inference CLI are on `main`; `model_score` is not a
  calibrated probability.
- The repository test suite passes **42/42** in the project environment; two
  pretrained-weight integration tests are skipped by default and both pass when
  explicitly enabled with cached weights and offline mode.
- `scripts/check_ablation_final.py` checks Panel A, the five-seed WildFake
  S5/S6 comparison, seed-0 reproduction, Panel C and Markdown/JSON consistency.
- Stage A and Stage B remain explicitly **PARTIAL** where historical GenImage
  cache identity and full clean-checkout reproduction are unavailable.
- PR #9 completes the five-seed S5/S6 comparison. The canonical-DINO variant
  loses **0.0061 +/- 0.0007 AUROC** and **0.1152 TPR@1% FPR** relative to the
  native-DINO system.

## Remaining work

- PR #8 is a Draft method/implementation contribution and is not required to
  claim the already merged experimental results.
- Final presentation preparation should use `docs/FINAL_RESULTS.md` and
  `docs/ablation-final.md` as the numeric sources.
- Historical GenImage row identity, original producer revisions and full
  reproduction remain **UNVERIFIED**. Do not relabel them as reproduced.

## Canonical contribution log

`docs/CONTRIBUTION_LOG.md` is the only contribution log. The former root
`CONTRIBUTION_LOG.md` was removed after PR #5 and PR #6 were consolidated.

## Paper handoff

Use `docs/FINAL_RESULTS.md` as the paper-safe numeric source. In particular:

- do not cite the retracted 0.967-0.986 LORSO range;
- do not call `model_score` a calibrated probability;
- do not describe in-distribution model metrics as cross-generator evidence.
