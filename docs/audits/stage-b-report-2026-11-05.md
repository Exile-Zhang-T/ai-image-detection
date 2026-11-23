# Stage B handoff — Jiacheng Bao [JC]

Date: 2026-11-05, Asia/Shanghai. **Status: PARTIAL.** Governance documents and the synthetic auditor are delivered; real-cache alignment, owner acceptance and full experimental reproduction remain unverified/blocked. Stage C is not executed or authorized by this report.

## 1. Stage A review closure

[PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5) started this turn at `d6c008e`, with three original commits, no new teammate commits, no review submissions/comments. The user's independent GPT-6 review is recorded as user-reported, not a GitHub teammate approval.

Necessary correction [`2c47814b571cf40ddaeeb94075aec8d6514d5c18`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/2c47814b571cf40ddaeeb94075aec8d6514d5c18) qualifies the adapter's absence as a main-baseline finding: the original is in unmerged JT PR4. It also distinguishes the proposed WildFake mean-token model from historical GenImage std concatenation. Pushed and remote SHA verified **16:42:48 +08:00**.

PR5 was marked **Ready for Review** and review requests to verified accounts **BK `hpyunq`** and **LJ `lijz0128`** succeeded. Identity evidence: PR3/issue2 for BK, issue1/JT contribution log for LJ, collaborator list for both. Concise questions on adapter provenance, original cache rows, historical data versions and representation were added to PR5. No self-approval or merge performed; actual teammate responses remain pending, subject to the final live PR check recorded in the handoff.

## 2. Repository and independence

- Main baseline: `35774bdf002a4e4a98d7392841548debefd35862`.
- Stage B branch: `member/jc/evaluation-protocol`; separate [Draft PR #6](https://github.com/Exile-Zhang-T/ai-image-detection/pull/6), base main.
- Stage A ancestry excluded. Only JC's contribution log text is retained, with Stage A links pinned to its immutable commit; no Stage A manifest/audit files or commits imported.
- Inspected JT proposal: `c252df621956f0d226cc96714d8b0de2aaf06b67`; no merge/cherry-pick of its production code. The adapter was found, not guessed or replaced.
- Author remains `Jiacheng Bao`, account-confirmed noreply email, authenticated GitHub `baobaowudi`.

## 3. Delivered artifacts

| File | Contribution |
|---|---|
| [evaluation-protocol.md](../evaluation-protocol.md) | Four requested protocol families; WildFake scope; train/selection/test/target-information matrix; source/split/condition contract |
| [cache-identity-contract.md](../cache-identity-contract.md) | Dataset revision/shard/source-row/parent/condition/split/seed/fold/feature-row contract, producer and checker limits |
| [audit_cache_identity.py](../../scripts/audit_cache_identity.py) | Read-only standard-library JSON sidecar checker; strict rejection, no truncation/reordering or production integration |
| [test_cache_identity.py](../../tests/test_cache_identity.py) | Twenty synthetic CLI contract tests, including malformed/ambiguous row populations and parent/split isolation declarations |
| [result-provenance.md](../result-provenance.md) | Representation dimensions, extraction/scope matrix, 12 result evidence rows and one/two/three-shard distinctions |
| [stage-b-validation-2026-11-05.json](stage-b-validation-2026-11-05.json) | Exact bounded commands, outputs, config snapshots, timestamps, source/bundle hashes and explicit scope |
| This report | Closure, review handoff and Stage C prerequisites |
| [Stage B plan](../superpowers/plans/2026-11-05-jc-stage-b.md) | Design decisions, work units and review focus |
| [CONTRIBUTION_LOG.md](../CONTRIBUTION_LOG.md) | JC continuity, actual contributions and publication receipts |

No teammate production fusion, model freeze, adapter, inference CLI, ablation, paper, old result or original verification file changed. A root/docs contribution-log location divergence with unmerged PR4 remains a team integration decision; no teammate record is overwritten.

## 4. Actual commits and publication

| Work unit | Full SHA / link | Remote verification (+08:00) |
|---|---|---|
| Stage A closure | [`2c47814b571cf40ddaeeb94075aec8d6514d5c18`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/2c47814b571cf40ddaeeb94075aec8d6514d5c18) | 2026-11-05 16:42:48 |
| B1 protocol governance | [`a69707f937dd3ec8b4cce38649dfc99119378470`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/a69707f937dd3ec8b4cce38649dfc99119378470) | 2026-11-05 16:48:55 |
| B2 identity auditor/tests | [`5ba4e0251cc689dac06b8a9d86ea3cf959630701`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/5ba4e0251cc689dac06b8a9d86ea3cf959630701) | 2026-11-05 16:56:38 |
| B3 result provenance/validation | Commit carrying this report | Own SHA and actual post-push verification time recorded in PR6/final handoff after publication |

Every unit uses real commits/pushes after relevant diff/check gates. PR6 was created immediately after B1 at **16:49:21 +08:00** and updated after later pushes. The final commit cannot contain its own final SHA; its actual receipt is recorded in the PR, avoiding a bookkeeping-only follow-up commit.

## 5. Actual tests and bounded validation

- `python -m unittest discover -s tests -v`: **20 tests passed**; this is the complete current-branch test discovery, not JT's unmerged model integration suite. Cases include equal-length reorder, missing middle/tail, false declared lengths, duplicate IDs/indices, invalid/missing metadata, semantic mismatch and same-parent variants spanning partitions. Real caches/images were not used.
- Initial RED failures were observed before full auditor implementation. A host TEMP ACL error was resolved by using workspace-local temporary directories, with no global TEMP/environment mutation. Exact final output and TDD history are recorded in validation JSON.
- Official CLIP/DINO **configuration JSON only** retrieved at immutable revisions: vision L10 width 768, projected width 512, DINO width 384. No backbone weights downloaded; historical loaded revisions remain unverified.
- J's tracked 29,748-byte probe bundle read with `allow_pickle=False`: SHA matched its report; CLIP parameter shapes 768 and DINO 384; threshold matched; reported split counts summed to 30,000. No training, real-image inference or accuracy recomputation.
- Inspected J result metadata: LOGO report records one seed; corrected multiseed report five; WildFake-to-GenImage report three and 6,000 rows per source. Parsed 115 tracked result JSON paths. These counts are metadata/file checks, not independently counted input samples.
- **45 tracked Python files** parsed successfully. Original production/result paths have no diff from main; branch merge base equals M.
- Direct `aidetect.data` import failed with `ModuleNotFoundError`. Existing `verify_pipeline.py` attempt failed on missing sklearn before its 19 checks. Full reproduction remains **BLOCKED**, not PASS.
- Global Python unchanged; no package installs, real-data/cache download, model inference or Stage C run. The auditor needs only standard library; an isolated scientific environment is deferred until approved real-input reproduction is possible.

Stored commands can be replayed from the repository. Metadata checks use the tracked validation JSON; J blob checks require fetching the referenced JT branch/Git object, not downloading its external datasets. No ignored scratch file is required for replay.

## 6. Owner confirmations and remaining risks

**JT:** confirm freeze/model/data scope, historical invocations and real cache index identity. PR4 checks metadata at `clip[index]` but later fits in direct positional coordinates; nonidentity/subset correctness is unverified. Source-matching diagnostics use later held fake-generator features; the `lorso` test mask excludes its named held real group. These are static owner questions, not claims of an actual wrong frozen metric.

**LJ:** confirm original adapter revision/skip behavior, physical row identity, producer receipts and integration interface. Existing feature-cache index cannot automatically stand in for source-row identity.

**BK:** confirm one/two/three-shard population, exact shared samples and representation for each ablation. Research method named `clip` can include DINO std; do not use the variable name as a CLIP-only label.

**YR:** preserve primary source, protocol and historical-vs-frozen model labels. Identity is not mapped to a verified GitHub account; no username guessed or paper edited.

The sidecar checker proves only **declared** metadata consistency. Two identically false/incomplete ledgers can pass. Actual cache bytes/row shape binding, parent lineage, exact/perceptual duplicates, rights, class/source coverage and protocol acceptance remain unresolved. The old 19-check suite does not certify these properties.

## 7. Stage C recommendations — not executed

Require explicit authorization; teammate-reviewed protocol and identity producer contract; approved immutable dataset/cache access and source terms; actual full-population hashes/shapes and physical row/parent mappings; agreed train/selection/calibration/test membership; isolated dependencies; JT/LJ-approved production integration. Then run exact/perceptual and variant-group leakage/alignment checks on those inputs, retaining failures and applicability scope. Do not reconstruct unknown historical IDs by position and call them verified.

Sole-agent author self-review is not independent review or teammate approval. PR5 and PR6 were subsequently reviewed and merged on 2026-11-23; the canonical contribution log is now `docs/CONTRIBUTION_LOG.md`. Stop after Stage B.


## 8. Post-merge governance correction — 2026-11-23

This appendix records current main at
[`1b4f203`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/1b4f20322d70b26d1eb148f9ff85cee996a25639).
The original November 5 observations and validation outcomes above retain their
historical scope. Stage A [PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5)
merged as `7c759136`, and Stage B
[PR #6](https://github.com/Exile-Zhang-T/ai-image-detection/pull/6) merged as `02f9a15`.

The [population contract](../evaluation-protocol.md#population-level-shard_scope--post-merge-correction-2026-11-23)
now defines an independent `shard_scope` and companion producer evidence.
The [v1 compatibility note](../cache-identity-contract.md#optional-population-declaration--2026-11-23)
makes it an optional declaration. The current auditor continues to check only
the existing v1 declared identities, order, metadata and protocol agreement;
it does not enforce population-declaration equality or correctness.

Current main includes JT's [Parquet adapter](../../src/aidetect/data/parquet_source.py)
and the [exporter's explicit index reordering](../../src/aidetect/freeze.py).
The exporter requires full, unique CLIP-row coverage and sorts DINO rows before
positional splitting. The [strict-LORSO evaluator](../../research/wildfake/scripts/eval_wildfake.py)
uses `real_source_masks()` to exclude the held real source from training and
validation and select it for testing. These incorporated corrections supersede
the corresponding current-code questions in the older snapshot.

[JT's current WildFake alignment statement](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5#issuecomment-6657959797)
is owner-reported evidence for the native-DINO handoff. Historical GenImage cache
identity, original producer revisions, invocation, source rows and parent-image
lineage remain **UNVERIFIED**. The 20 synthetic tests establish declared-sidecar
consistency within their tested cases. Actual feature bytes, complete population,
real-image identity and leakage freedom require separate evidence and authorization.
Merged Stage A/B documents provide no Stage C authorization.

Suggested owner follow-up from the post-merge audit: the team-status owner should
update `docs/TEAM_STATUS.md`, which still calls merged PR #8 Draft, and distinguish
the default 40-pass/two-skip run from separately enabled pretrained-test results.
LJ/JT's [Windows PNG acceptance follow-up](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7#issuecomment-7095185169)
remains a separate runtime acceptance issue. A project-reference environment's
successful run does not close that Windows discrepancy.
