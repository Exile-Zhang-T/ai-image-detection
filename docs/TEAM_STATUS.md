# Team Integration Status

As of 2026-11-05 HKT.

## Open branches and pull requests

| Workstream | Branch | PR | State |
|---|---|---|---|
| JT: model freeze, evaluation, handoff | `member/jt/model-freeze` | #4 | Open, review requested from LJ, both review comments addressed |
| LJ: single-image CLI | `member/ljz/inference-cli` | #7 | Draft, depends on #4 |
| BK: ablation matrix | `member/bk/ablation` | #3 | Draft, decisions incorporated |
| JC: data provenance | `member/jc/data-manifest` | #5 | Open |
| JC: evaluation protocol | `member/jc/evaluation-protocol` | #6 | Draft |

## Verified integration

- PR #4 branch plus PR #3 branch plus PR #7 branch was merged in a temporary
  worktree at `ef8b8cd`.
- The combined tree passed **22/22 tests**, including both real-image inference
  fixtures; two integration groups were enabled.
- The original pipeline verification remains **19/19 checks passed**.
- PR #4 contains a versioned model, test fixtures, `docs/FINAL_RESULTS.md`, and
  the research handoff.

## Merge order

1. Obtain LJ approval and merge #4.
2. Merge #5.
3. Rebase #6 on updated `main`, consolidate its contribution entries into
   `docs/CONTRIBUTION_LOG.md`, remove its root `CONTRIBUTION_LOG.md`, then merge.
4. Rebase #3 on updated `main`; run its matrix harness and repository tests.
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
