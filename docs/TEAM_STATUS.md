# Team Integration Status

As of 2026-11-05 HKT.

## Open branches and pull requests

| Workstream | Branch | PR | State |
|---|---|---|---|
| JT: model freeze, evaluation, handoff | `member/jt/model-freeze` | #4 | Open, latest head verified; LJ re-review requested |
| LJ: single-image CLI | `member/ljz/inference-cli` | #7 | Draft, JT-approved; depends on #4 |
| BK: ablation matrix | `member/bk/ablation` | #3 | Draft, decisions incorporated; one provenance correction requested |
| JC: data provenance | `member/jc/data-manifest` | #5 | Open, JT-approved; rebase after #4 |
| JC: evaluation protocol | `member/jc/evaluation-protocol` | #6 | Draft |

## Verified integration

- The latest PR #4 head, `fc1b32b`, passes **15/15 tests** with real-model
  integration enabled, including both PNG/JPEG fixtures.
- The original pipeline verification passes **19/19 checks**, and
  `git diff --check main...HEAD` is clean on PR #4.
- PR #3 head `651f708` passed `--render-only` and a cache-backed
  `l10,dino_patch_std` smoke run with seeds 0-1 and no missing keys.
- The latest temporary PR #4 (`9e96a0c`) + PR #3 (`651f708`) + PR #7
  (`e4c4c20`) merge passes **22/22 tests** with both integration groups enabled.
  Its original pipeline passes **19/19 checks** when the local caches and raw data
  are mounted.
- PR #5 and PR #7 each have a JT approval. PR #3 still needs its provenance
  correction, and PR #6 still awaits its requested independent review.
- PR #4 contains a versioned model, test fixtures, `docs/FINAL_RESULTS.md`, and
  the research handoff.

## Merge order

1. Obtain LJ approval and merge #4.
2. Merge #5.
3. Rebase #6 on updated `main`, consolidate its contribution entries into
   `docs/CONTRIBUTION_LOG.md`, remove its root `CONTRIBUTION_LOG.md`, then merge.
4. After BK fixes the S5/S6 provenance-label mismatch, rebase #3 on updated
   `main`, run its matrix harness and repository tests, then request JC's review
   and merge.
5. Rebase #7 on updated `main`; run full integration tests, then mark ready and
   merge.

## Known conflict

PR #5 and PR #6 both add root `CONTRIBUTION_LOG.md`. A sequential merge test
produces an add/add conflict. The canonical log location is
`docs/CONTRIBUTION_LOG.md`. Do not maintain two contribution logs.

## Paper handoff

Use `docs/FINAL_RESULTS.md` as the paper-safe numeric source. In particular:

- do not cite the retracted 0.967-0.986 LORSO range;
- do not call `model_score` a calibrated probability;
- do not describe in-distribution model metrics as cross-generator evidence.
