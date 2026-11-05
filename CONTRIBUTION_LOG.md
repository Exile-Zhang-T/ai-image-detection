# Contribution Log

Append contributions under the relevant member heading; preserve other members' records.

## JC — Jiacheng Bao — Data & Evaluation Governance

### 2026-11-05 — Stage A / unit A1: source provenance

- Account verified as `baobaowudi` (GitHub connector and CLI); repository push permission confirmed. Exact noreply address confirmed in the account's official GitHub email settings; repository-local author set to Jiacheng Bao. No private contact email committed.
- Baseline main: `35774bdf002a4e4a98d7392841548debefd35862`; fresh dedicated checkout on `member/jc/data-manifest`.
- Added initial data manifest and eight-source metadata snapshot, including revision IDs and server-advertised shard digests, with licensing gaps explicitly UNVERIFIED.
- Read the requested README, verification/results documents and fetch/audit/verification scripts, plus directly related extraction/evaluation paths.
- This entry is carried by the A1 commit. Commit/push SHA, verified remote timestamp and Draft PR URL will be appended after those operations succeed; no experiment PASS is claimed.
- Execution follows the [Stage A plan](docs/superpowers/plans/2026-11-05-jc-stage-a.md). Stage B-E are outside current authorization.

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
