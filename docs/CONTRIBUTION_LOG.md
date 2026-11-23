# Contribution Log

Every member should add a short entry after each substantive merged pull request.
Do not count whitespace-only changes or an upload performed by another member.

## Format

```text
YYYY-MM-DD | Member [TAG] | Branch | Commit/PR | Delivered artifact | Reviewer
```

## Entries

2026-11-05 | ZHANG, Jintong [JT] | `member/jt/model-freeze` | PR #4 (`266af9d`, `83b2943`, `4611012`, `0d068a3`, `6149d47`, `abf33f8`, `ef8b8cd`, `522bd5b`) | Packaged data module, frozen detector, runtime backend, reference fixtures, WildFake handoff, diffusion and LORSO corrections, cache-index alignment, Python floor, and paper-safe result map | Reviewer: LI, Jinzhang (`lijz0128`)

2026-11-11 | lijz0128 [ljz] | `member/ljz/inference-cli` | [PR #7](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7) (`7fad7c2`, `a91ee37`) | Single-image JPEG/PNG inference CLI, offline CPU integration tests, input validation, and usage documentation | Reviewer: Exile-Zhang-T

2026-11-18 | ZHANG, Bingkun [BK] | `member/bk/ablation` | [PR #3](https://github.com/Exile-Zhang-T/ai-image-detection/pull/3) (`0ba5d88`, `30d858e`, `b917f9a`, `af305bf`, `5a0be5b`, `22d13d5`, `0c1fb06`, `c65e078`, `7056564`; merge `454bc46`) | Ablation matrix and harness; Nov 9 pooled table; paper-v1 shard-0 table, figure and LaTeX insert; representation/provenance audit and checker | Reviewer: BAO, Jiacheng (`baobaowudi`) |

## Audit rules

- Every member must use their own GitHub identity.
- Merge with a merge commit or rebase merge; do not squash away authors.
- A valid contribution has a concrete artifact, test, result table, figure,
  section, or review output.
- Final contribution statements must reference commit or pull-request URLs.

## Stage A contribution record for open PR #5

The November 5 entries below record work and publication as of that date. The [November 17 review](audits/stage-a-report-2026-11-05.md#11-post-merge-review--2026-11-17) records the current integration and validation.

## JC — Jiacheng Bao — Data & Evaluation Governance

### 2026-11-05 — Stage A / unit A1: source provenance

- Account verified as `baobaowudi` (GitHub connector and CLI); repository push permission confirmed. Exact noreply address confirmed in the account's official GitHub email settings; repository-local author set to Jiacheng Bao. No private contact email committed.
- Baseline main: `35774bdf002a4e4a98d7392841548debefd35862`; fresh dedicated checkout on `member/jc/data-manifest`.
- Added initial data manifest and eight-source metadata snapshot, including revision IDs and server-advertised shard digests, with licensing gaps explicitly UNVERIFIED.
- Read the requested README, verification/results documents and fetch/audit/verification scripts, plus directly related extraction/evaluation paths.
- This entry is carried by the A1 commit. Commit/push SHA, verified remote timestamp and Draft PR URL will be appended after those operations succeed; no experiment PASS is claimed.
- Execution follows the [Stage A plan](superpowers/plans/2026-11-05-jc-stage-a.md). Stage B-E are outside current authorization.

### A1 publication evidence

- Commit: [`97b4981a98d050af16e3ca22e38e812f868a362b`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/97b4981a98d050af16e3ca22e38e812f868a362b), `docs(data): audit dataset provenance [JC]`.
- Remote branch verified by `git ls-remote --heads origin member/jc/data-manifest` at **2026-11-05 16:23:27 +08:00**; returned the same full SHA.
- Immediately created [Draft PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5), author `baobaowudi`, base `main`, at **2026-11-05 16:23:50 +08:00**.
- Before commit: metadata JSON parsed, eight successful metadata responses, advertised hash/size structure consistent, nine local Markdown links resolved. Initial Markdown hard-break whitespace was removed; final staged/unstaged `diff --check` passed. These are documentation checks, not experiment validation.

### 2026-11-05 — Stage A / unit A2: code-to-claim inventory

- Added a baseline-pinned static audit tracing acquisition, decoder availability, preprocessing, current fixed-source transfer/LOGO paths, source/condition distinction, cache row alignment, real-image identity and historical verification scope.
- Documented missing `aidetect.data`, lack of persisted CLIP/DINO row IDs, length-based fusion, in-sample shuffle-control limits, representation/robustness mismatch and one/two/three-shard document drift.
- Expanded the initial manifest with explicit identity requirements and a claim-status matrix. No pipeline, results, paper or teammate implementation changed.
- Cross-member questions for JT/LJ/BK/YR are recorded in the audit/PR for confirmation; no resolution or experimental PASS is implied.
- This entry is carried by the A2 commit; its push evidence is appended after publication succeeds.

### A2 publication evidence

- Commit: [`fd99b0d774a686c755b6886d41bbbedc91a796e5`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/fd99b0d774a686c755b6886d41bbbedc91a796e5), `docs(data): map pipeline provenance and audit gaps [JC]`.
- Remote branch verified at **2026-11-05 16:27:09 +08:00** by `git ls-remote`; returned the same full SHA. Draft PR #5 updated after this push.
- Before commit: five fetch/audit/source-metadata mappings agreed; 12 local Markdown links and 19 baseline-pinned source references resolved; protected implementation/result/paper paths had no diff; staged/unstaged `diff --check` passed.

### 2026-11-05 — Stage A / unit A3: validation and handoff

- Added exact timestamped bounded-check commands, exit codes and outputs, plus the [Stage A report](audits/stage-a-report-2026-11-05.md).
- Successfully parsed 43 tracked Python files and checked five source mappings. Ran existing rank-AUC and canonicalization functions in isolation on synthetic inputs; scope explicitly excludes models, real images and cache alignment.
- Actual environment/audit/pipeline commands failed on missing dependencies; direct `aidetect.data` import failed independently. No 19-check PASS claimed; no real-data experiment or new leakage-control implementation run.
- Stage A status PARTIAL. Historical `docs/verification.md`, teammate code, experimental numbers, paper and presentation remain unchanged. Stage B-E and teammate review/merge remain pending.
- A3's full SHA and actual remote verification timestamp are published in Draft PR #5 and the final handoff after push; a commit cannot contain its own final hash.
- Final artifact gate resolved 22 local Markdown links and 19 baseline-pinned source references, validated eight metadata records and retained all four actual failed runtime/import outcomes. Protected paths remained unchanged.

### 2026-11-05 — Stage A review closure

- User reported independent GPT-6 review and conditionally authorized Stage B. GitHub recheck found PR #5 open/Draft at `d6c008e`, three commits, no review submissions/comments or teammate commits.
- Added the necessary scope correction: the original adapter exists in JT's unmerged PR #4 (`c252df621956f0d226cc96714d8b0de2aaf06b67`); it remains absent on baseline main. Recorded the ignore-rule cause, physical row-index exposure, and remaining cache identity gap without copying implementation.
- Distinguished JT's proposed WildFake DINO-mean late-fusion freeze from the historical GenImage DINO-std concatenation. No freeze decision or metrics changed; full reproduction remains BLOCKED.
- Verified reviewer identities: BK = `hpyunq` through PR #3 / issue #2; LJ = `lijz0128` through issue #1 and JT's contribution log. Both appear as repository write collaborators. Ready/review-request outcomes and this closure commit's publication receipt are recorded in PR #5 after the operations succeed.
