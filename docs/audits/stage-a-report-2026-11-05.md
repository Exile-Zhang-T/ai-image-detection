# Stage A handoff report — JC

Date: 2026-11-05, Asia/Shanghai. Owner: Jiacheng Bao (JC), Data & Evaluation Governance.

## 1. Overall status: PARTIAL

Stage A's initial manifest, provenance snapshot, static code audit and incremental Draft PR have been delivered. Clean-checkout experimental reproduction is blocked by missing dependencies, an absent tracked data adapter and unavailable local data/caches. No historical full-suite PASS is asserted. Stage B-E have not been executed; stop here for the user's independent ChatGPT/GPT-6 review.

## 2. Identity and permissions

- GitHub connector `get_user_login` and authenticated CLI `/user` both returned `baobaowudi`, account ID `150325925`.
- Repository connector reported `push: true`, `pull: true`, `admin: false`; actual pushes verified write access.
- Initial Git author name/email were unset. Repository-local author is now `Jiacheng Bao <150325925+baobaowudi@users.noreply.github.com>`.
- The exact noreply address was read from the signed-in account's official GitHub email settings. The page also showed a verified primary email, which is omitted here. The address was not guessed from a display name.
- `gh api user/emails` returned 404 with an insufficient-scope message (`user` scope absent); no scope escalation, new OAuth, device login or MFA bypass was attempted. Existing browser session supplied the email evidence.
- Sandboxed CLI initially reported connection/authentication failure. Network-enabled read-only validation confirmed the existing token was valid. No credential/token contents are included in artifacts.

## 3. Repository and branch

- Remote: [Exile-Zhang-T/ai-image-detection](https://github.com/Exile-Zhang-T/ai-image-detection), private, default branch `main`.
- Dedicated local checkout: `E:\HKUST\COMPUTER VISION\jc-ai-image-detection`.
- Work branch: `member/jc/data-manifest`.
- Baseline main: [`35774bdf002a4e4a98d7392841548debefd35862`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/35774bdf002a4e4a98d7392841548debefd35862).
- Initial clone transfer stalled under the system credential helper; it was stopped, then origin/main was fetched using the existing verified `gh` credential helper. The member branch was created from that fetched main. No work was performed on a main checkout.

## 4. Actual work delivered

Read the requested README, verification document, results log, fetch/audit/verification scripts and related extraction, fusion, split, degradation and CNNDetection paths. Added an initial source/shard manifest, source metadata evidence, code-to-claim findings and bounded runtime evidence. Kept observed metadata, static code, historical claims and UNVERIFIED items distinct.

Eight Hugging Face metadata responses were obtained without downloading shards/images/models. The snapshot includes mirror revisions, advertised LFS digests/sizes and license tags. Upstream GenImage/CNNDetection license statements were inspected; chain of rights and source-image permissions remain UNVERIFIED. No final licensing clearance is claimed.

## 5. Files added/updated by this branch

All seven files below are new relative to the baseline; later increments update them in place.

| File | Purpose |
|---|---|
| [data-manifest.md](../data-manifest.md) | Initial dataset/source/shard/preprocessing/split inventory and open identity/licensing questions |
| [stage-a-source-metadata-2026-11-05.json](stage-a-source-metadata-2026-11-05.json) | Eight-source timestamped metadata snapshot; advertised hashes, not local-byte verification |
| [stage-a-code-audit-2026-11-05.md](stage-a-code-audit-2026-11-05.md) | Baseline-pinned code references, claim drift and verification follow-up |
| [stage-a-validation-2026-11-05.json](stage-a-validation-2026-11-05.json) | Exact commands, timestamps, exit codes and stdout/stderr of bounded checks |
| This report | Stage A handoff and independent review scope |
| [Stage A plan](../superpowers/plans/2026-11-05-jc-stage-a.md) | Authorized boundaries, work-unit plan and progress |
| [CONTRIBUTION_LOG.md](https://github.com/Exile-Zhang-T/ai-image-detection/blob/2c47814b571cf40ddaeeb94075aec8d6514d5c18/CONTRIBUTION_LOG.md) | JC-only contribution/publication evidence; no pre-existing member log was present at baseline |

No scripts, model/CLI/ablation implementation, original verification conclusions, detailed experiment results, paper or presentation artifacts were changed.

## 6. Real commits and publication evidence

| Unit | Commit / content | Verified publication time (+08:00) |
|---|---|---|
| A1 | [`97b4981a98d050af16e3ca22e38e812f868a362b`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/97b4981a98d050af16e3ca22e38e812f868a362b) — `docs(data): audit dataset provenance [JC]` | 2026-11-05 16:23:27, remote SHA matched |
| A2 | [`fd99b0d774a686c755b6886d41bbbedc91a796e5`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/fd99b0d774a686c755b6886d41bbbedc91a796e5) — `docs(data): map pipeline provenance and audit gaps [JC]` | 2026-11-05 16:27:09, remote SHA matched |
| A3 | Commit carrying this report — `docs(data): record Stage A validation and handoff [JC]` | Full SHA and actual post-push verification time are recorded in the final PR body and chat handoff after publication |

A commit cannot embed its own final SHA. A3's publication receipt belongs in the PR/final handoff; this document does not invent a future SHA or push success.

## 7. Draft PR

[Draft PR #5](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5), authored by `baobaowudi`, base `main`, head `member/jc/data-manifest`. Created at **2026-11-05 16:23:50 +08:00**, immediately after the first verified push; updated after later increments. Remains Draft for review. No merge, self-approval or teammate review is claimed.

## 8. Checks actually run

The [machine-readable validation record](stage-a-validation-2026-11-05.json) contains exact command arguments and outputs, including inline code for isolated checks.

| Check | Actual outcome | Applicability |
|---|---|---|
| Python version | Exit 0: Python 3.13.13 | Current Windows interpreter, not historical M4/MPS environment |
| Dependency inventory | Exit 0 diagnostic: NumPy/Pillow available; pandas/scipy/pyarrow/sklearn/torch/transformers absent | Environment readiness is incomplete |
| `python scripts/fetch_data.py --help` | Exit 0; only `--pilot` and help are implemented | CLI parsing only; no download |
| `python scripts/check_env.py` | Exit 1, missing `sklearn` | Environment check failed before completion |
| `python scripts/audit_data.py --limit 1 --out experiments/stage_a_audit.csv` | Exit 1, missing `pandas` | No images audited, no sample counts verified |
| `python scripts/verify_pipeline.py` | Exit 1, missing `sklearn` | None of the 19 checks executed; not 19/19 PASS and not 19 numerical failures |
| Import `aidetect.data.iter_parquet` with `src` on path | Exit 1, `No module named 'aidetect.data'` | Independent clean-checkout blocker even after dependency installation |
| AST syntax parse | Exit 0: all 43 tracked Python files parse | Syntax only; no imports or runtime assurance |
| Source configuration/metadata join | Exit 0: five fetch/audit/metadata mappings agree; eight metadata records successful | Filename/configuration consistency only |
| Existing `manual_auc`, isolated by AST | Exit 0: three cases agree with a pairwise reference, including tied scores; synthetic historical-style input gives 0.760950 | No sklearn-wrapper comparison; not full verification suite |
| Three existing canonicalizers, isolated by AST | Exit 0: identical 128x128 RGB output for one synthetic input | No real dataset, model processor or cache equality exercised |
| Input inventory | Diagnostic: `data/raw` and four named feature caches absent | No experimental input available locally |
| Documentation checks before A1/A2 | JSON, link/mapping checks passed; A2 resolved 12 local links and 19 pinned source references | Documentation/evidence structure only |
| Final artifact integrity gate | Exit 0: 22 local links, 19 pinned references, eight metadata records; four expected failed runtime/import outcomes retained | Documentation/evidence only; protected paths unchanged |
| Git diff gates | Unstaged and staged `diff --check` before each commit; protected-path diff empty | Publication hygiene; not model accuracy |

No packages were installed into the shared interpreter. Installing packages alone would not supply the missing tracked adapter, approved dataset bytes or historical caches, so the failures were recorded instead of launching costly reconstruction. No custom production tests were introduced for this documentation-only change.

## 9. Unverified issues, risks and blockers

- Missing tracked `aidetect.data` and absent local dependencies/data/caches block clean-checkout experiment execution.
- Actual sample counts, shard row order, class/domain coverage, corrupt-image skip policy, local hashes and historical acquisition/pooling commands are UNVERIFIED.
- CLIP/DINO caches do not persist stable input row IDs in reviewed writes; min-length/index fusion does not prove alignment.
- Index disjointness and near-chance historical controls do not prove source-image deduplication. No actual leakage was demonstrated or ruled out by this audit.
- README, verification, result notes, summary JSON and paper have one/two/three-shard scope drift. Detailed run outputs are unavailable; rounded-number agreement is not reproduction.
- L10 CLS dimension naming and projected-global degradation path need JT confirmation. LOGO/shared-real/domain-holdout interpretations need an explicit protocol decision.
- License tags/upstream statements do not complete the mirror/source-image rights chain.
- At least one teammate-reviewed and merged PR by Nov 9 remains a future acceptance requirement; Draft creation is not review/merge. Private-profile contribution visibility was not changed or promised.

## 10. Stage B recommendations — not executed

1. Confirm with LJ where the original data adapter lives; restore its tracked provenance through owner review, then choose an isolated reproducible environment.
2. Obtain existing approved input/cache inventories and historical commands before deciding whether any additional download is necessary.
3. Agree a written distinction between fixed BigGAN transfer, fake-generator LOGO with a shared real pool, and paired real-domain holdout. Specify source/condition/split/seed/fold keys and permissible target-data access.
4. Approve stable parent image IDs and cache row-identity joins before validating sample alignment or claiming split safety; specify exact/perceptual leakage tests for Stage C.
5. Resolve per-table shard/condition and final representation provenance with JT/BK/YR; retain earlier results with explicit scope labels rather than overwrite their history.

Author self-review checked scope, citations, status vocabulary, failure reporting, contribution evidence and unchanged protected paths. It is not independent review. The required next gate is the user's independent ChatGPT/GPT-6 review, followed by explicit Stage B authorization; merge requires teammate action or separate authorization.


## 11. Post-merge review — 2026-11-17

Stage A incorporated [main at `4ac8f15`](https://github.com/Exile-Zhang-T/ai-image-detection/commit/4ac8f15c1b24073558a1637dfa2346234b6e6256) by a normal merge. The sections above and the November 5 JSON files describe the original audit. The historical root log link now points to its immutable November 5 copy. JC's contributions are also in the [canonical contribution log](../CONTRIBUTION_LOG.md), alongside the JT and LJ entries.

| Area | Current evidence and boundary |
|---|---|
| Data adapter and imports | [PR #4](https://github.com/Exile-Zhang-T/ai-image-detection/pull/4) added the tracked [package export](../../src/aidetect/data/__init__.py) and [Parquet adapter](../../src/aidetect/data/parquet_source.py). Importing `Sample` and `iter_parquet` with PyArrow and Pillow now succeeds. The adapter reads physical shard rows, keeps their pre-skip index and skips rows when opening the image raises. The adapter does not establish the historical producer revision, downstream row IDs or behavior for every lazy-decode failure. |
| Frozen model | [PR #4](https://github.com/Exile-Zhang-T/ai-image-detection/pull/4) added [freeze/export](../../src/aidetect/freeze.py), [bundle loading](../../src/aidetect/inference.py), the [runtime](../../src/aidetect/model_runner.py), [probe bundle/report](../../artifacts/models/) and [reference fixtures](../../tests/fixtures/). The frozen WildFake system uses 768-d CLIP L10 CLS on canonical input and 384-d native DINO mean, with separate probes and a 50:50 score average on the seed-0 70/15/15 in-distribution protocol. See [MODEL_FREEZE.md](../MODEL_FREEZE.md). |
| Current WildFake cache alignment | [JT's owner check](https://github.com/Exile-Zhang-T/ai-image-detection/pull/5#issuecomment-6657959797) covers the private 30,000-row native-DINO handoff. JT checked full population and identity indices, with exact label, group and condition agreement at `clip[index]`. [The exporter correction](https://github.com/Exile-Zhang-T/ai-image-detection/commit/abf33f8) requires full coverage and reorders DINO by index before splitting. The permutation regression passed here on synthetic inputs. The [handoff manifest](../../artifacts/manifests/wildfake-30k.json) records artifact metadata. This run did not read private cache bytes or verify parent-image identity or the canonical-DINO control cache. |
| Inference entry point | [PR #7](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7) added the [JPEG/PNG CLI](../../scripts/predict_image.py), [usage guide](../inference-cli.md) and [CLI tests](../../tests/test_predict_image.py). The non-weight CLI tests passed. Pretrained CPU inference remains blocked locally. |
| Historical GenImage identity | **UNVERIFIED.** Exact historical revisions and acquisition/pooling commands, pre-skip row and parent-image identities, cache keys and digests, CLIP/DINO order, source-image leakage, source-image rights and per-table sample membership remain open. The historical CLIP/DINO writes omit stable source-row IDs, and the old concatenation code truncates by length and pairs positionally. GenImage measures remain DOCUMENTED-ONLY. The WildFake mean late fusion and historical GenImage patch-std concatenation are separate evaluations. |

### Current validation

Windows 11 build 26200, Python 3.13.13, isolated environment. NumPy 2.5.5, pandas 3.1.1, Pillow 13.0.0, SciPy 1.18.1, scikit-learn 1.9.1 and PyArrow 26.0.1.

- `python -m unittest discover -s tests -v` with `RUN_MODEL_INTEGRATION=0`, `HF_ALLOW_DOWNLOAD=0`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` exited 0. Of 22 tests, 20 passed and 2 skipped for pretrained weights. The suite uses synthetic inputs for the cache exporter and strict LORSO regressions.
- Direct adapter import, `python scripts/fetch_data.py --help` and `python scripts/audit_data.py --help` each exited 0. No pilot download or real shard audit was run.
- `check_env.py` and the end-to-end `verify_pipeline.py` remain BLOCKED in this environment. The isolated validation environment lacks Torch/Transformers, the backbone weights were not found, and the historical GenImage shards and feature caches are unavailable. The historical 19 checks were not rerun.
- Independent CPU fixture acceptance requested in [PR #7](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7#issuecomment-6893029969) is **BLOCKED**. The documented run is `RUN_MODEL_INTEGRATION=1 python -m unittest discover -s tests -v` with offline mode enabled and cached backbones. The [JPEG fixture](../../tests/fixtures/expected_ai.json) expects `ai` at 0.9897354599926206 and the [PNG fixture](../../tests/fixtures/expected_real.json) expects `real` at 0.6502269765005974, each within 0.0005 absolute. No observed CPU scores are available from this run.

**Verdict:** Current tracked adapter and non-weight repository checks pass within their tested scope. Narrow the November 5 **PARTIAL** verdict for current-code readiness to that scope. Overall provenance remains **PARTIAL** and historical experimental reproduction remains **BLOCKED**.
