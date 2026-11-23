# Contribution Log

Append contributions under the relevant member heading; preserve other members' records.

## JC — Jiacheng Bao — Data & Evaluation Governance

### 2026-11-05 — Stage A / unit A1: source provenance

- Account verified as `baobaowudi` (GitHub connector and CLI); repository push permission confirmed. Exact noreply address confirmed in the account's official GitHub email settings; repository-local author set to Jiacheng Bao. No private contact email committed.
- Baseline main: `35774bdf002a4e4a98d7392841548debefd35862`; fresh dedicated checkout on `member/jc/data-manifest`.
- Added initial data manifest and eight-source metadata snapshot, including revision IDs and server-advertised shard digests, with licensing gaps explicitly UNVERIFIED.
- Read the requested README, verification/results documents and fetch/audit/verification scripts, plus directly related extraction/evaluation paths.
- This entry is carried by the A1 commit. Commit/push SHA, verified remote timestamp and Draft PR URL will be appended after those operations succeed; no experiment PASS is claimed.
- Execution follows the [Stage A plan](https://github.com/Exile-Zhang-T/ai-image-detection/blob/2c47814b571cf40ddaeeb94075aec8d6514d5c18/docs/superpowers/plans/2026-11-05-jc-stage-a.md). Stage B-E are outside current authorization.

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

- Added exact timestamped bounded-check commands, exit codes and outputs, plus the [Stage A report](https://github.com/Exile-Zhang-T/ai-image-detection/blob/2c47814b571cf40ddaeeb94075aec8d6514d5c18/docs/audits/stage-a-report-2026-11-05.md).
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

### 2026-11-05 — Stage B / B1: evaluation protocol governance

- Stage A closure commit [2c47814](https://github.com/Exile-Zhang-T/ai-image-detection/commit/2c47814b571cf40ddaeeb94075aec8d6514d5c18) pushed and SHA verified at 16:42:48 +08:00. PR #5 marked Ready for Review; verified reviewers BK `hpyunq` and LJ `lijz0128` requested. No teammate approval/merge claimed; full experimental reproduction remains BLOCKED.
- Stage B branch `member/jc/evaluation-protocol` starts independently at latest main `35774bdf002a4e4a98d7392841548debefd35862`; no Stage A commits inherited. Only JC's contribution-log text is retained for continuity; Stage A artifact dependencies are external PR links. JT's proposed `docs/CONTRIBUTION_LOG.md` is unmerged; shared log-location consolidation remains an integration decision, not a silent move.
- Added the protocol matrix and source/split/condition/selection contract, separating fixed BigGAN transfer, shared-real LOGO, unverified paired-domain holdout, class holdout, WildFake W-SEEN/LOGO and target-calibrated/target-informed diagnostics.
- Inspected original adapter and frozen model in JT PR4 at `c252df621956f0d226cc96714d8b0de2aaf06b67`; no replacement adapter, production change, large download or global environment mutation.
- This entry is carried by B1; publication receipt follows after actual push. Stage C is not authorized.

### B1 publication receipt

- Commit [`a69707f937dd3ec8b4cce38649dfc99119378470`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/a69707f937dd3ec8b4cce38649dfc99119378470), `docs(eval): define evaluation protocol governance [JC]`; remote SHA verified at 2026-11-05 16:48:55 +08:00.
- Immediately created separate [Draft PR #6](https://github.com/Exile-Zhang-T/ai-image-detection/pull/6) at 16:49:21 +08:00, base main. Four local links, main merge base and absence of Stage A ancestry checked; staged/unstaged diff checks passed.

### 2026-11-05 — Stage B / B2: identity contract and synthetic validation

- Added the cache identity contract and standalone read-only standard-library CLI; no production fusion, adapter, inference or ablation implementation changed.
- Added 20 synthetic CLI tests for reordered/missing/truncated rows, absent/invalid metadata, identity/label/parent/split mismatches and valid branch-specific preprocessing. Full discovery passes at the stated synthetic scope.
- TDD evidence: initial CLI test failed for missing implementation; added rejection cases failed against the minimal accepting implementation (17 tests, 61 failed subcase assertions). Additional parent/assignment cases exposed four failed assertions; final 20 tests pass after strict validation. Initial host TEMP permission error was isolated; scratch moved inside workspace. Seed/fold mismatch fixtures were made uniform per sidecar to distinguish schema rejection from cross-cache mismatch.
- The output explicitly states declared-metadata scope and `feature_bytes_verified=false`; it cannot certify actual cache bytes, complete population or real-image leakage.
- Noted PR4's partial index checks and conditional common-coordinate risk for JT confirmation; did not modify the exporter. Publication receipt follows after push.

### B2 publication receipt

- Commit [`5ba4e0251cc689dac06b8a9d86ea3cf959630701`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/5ba4e0251cc689dac06b8a9d86ea3cf959630701), `test(data): add strict cache identity sidecar audit [JC]`; remote SHA verified 2026-11-05 16:56:38 +08:00. Draft PR6 updated afterward.
- Pre-commit full test discovery passed all 20 synthetic tests; syntax/local-link and staged/unstaged diff checks passed. This is not a real-cache or 19-check pipeline PASS.

### 2026-11-05 — Stage B / B3: representation and result provenance

- Added representation and 12-row result evidence matrices, scoped single/two/three-shard claims, explicit historical-vs-current structural checks, bounded validation JSON and Stage B report.
- Independently checked official small model config JSONs and JT's tracked 29,748-byte probe bundle: widths 768/512/384 as applicable, bundle hash/shape/threshold consistent with report. No backbone download, fitting, inference or metric reproduction.
- Current branch: 20 synthetic tests pass; 45 tracked Python files parse. Main-based adapter import and original pipeline attempt fail on missing module/sklearn; full reproduction remains BLOCKED. Owner questions remain open; Stage B status PARTIAL.
- No global environment, original production code, historical results, paper or ablation modifications. Stage C is not executed. Final publication SHA/time is recorded in PR6 and the final handoff after actual push.
