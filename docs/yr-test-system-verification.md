# YR Detection Lab verification — 2026-11-18

Branch: `member/yr/interactive-test-system`.
Scope: new local interactive evaluation tooling plus existing inference contract.

## Results

| Check | Observed result |
|---|---|
| New evaluation/server suite | 16/16 pass |
| Full repository suite with real-model integration enabled | 38 tests: 36 pass, 2 fail; no skips |
| Frontend syntax | `node --check web/test-system/app.js` passes |
| Patch whitespace | `git diff --check` passes |
| Browser | Reference image loading, before/after corruption preview, synthetic teaching data, ROC/reliability plotting, threshold interaction, condition switching and error filtering verified |
| Actual inference | Both reference images classified correctly on CPU using official cached weights |
| Actual robustness smoke run | 2 images × 5 conditions = 10 rows, completed, zero runtime errors |
| Actual export | Browser JSON export saved a parseable file under the local exports directory |
| Responsive layout | Desktop and narrow app-panel layouts visually inspected |

The 2-image run verifies execution, not statistical performance. Its AUROC,
calibration errors or corruption outcomes must not be used as research claims.

## Known integration failure — do not hide or loosen tolerance

Existing golden-score checks fail for the real PNG fixture in both
`test_model_runner_integration` and `test_predict_image`. These are two tests
of the same underlying numerical discrepancy, not two classification failures.

| Fixture | Repository reference | Observed CPU score | Absolute tolerance | Outcome |
|---|---:|---:|---:|---|
| real_imagenet_sample.png | 0.6502269765005974 | 0.6548326212044098 | 0.0005 | score fails; label remains real |
| ai_biggan_sample.jpg | 0.9897354599926206 | approximately 0.989870 | 0.0005 | score passes; label remains ai |

The discrepancy also occurred using the pre-existing system Transformers 4.41.2
(real score 0.6536173257310754). That version is below the repository minimum;
retesting with Transformers 4.45.2 did not resolve the discrepancy. The exact
cause has **not** been established. The base runner, bundle, reference values
and test tolerances have not been changed to force a pass.

The interactive server now checks known fixture byte hashes automatically and
records expected/observed score, tolerance, error and label agreement. A drift
notice is visible in image results, experiment records and exported JSON.
JT/LJ should compare the original reference environment, processors and image
codec/backbone behavior before accepting exact-score reproducibility.

## Tested environment

- Windows, Python 3.12, CPU.
- Project `.venv` created with system-site packages to reuse installed PyTorch.
- PyTorch 2.11.0, Transformers 4.45.2, NumPy 2.4.4, Pillow 12.2.0.
- scikit-learn 1.9.1, SciPy 1.18.1 installed inside `.venv` for repository tests.
- CLIP `openai/clip-vit-base-patch32`: snapshot
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- DINO weights and processor/config are cached from official
  `facebook/dinov2-small`; see the local cache for revision metadata.
- Weights stored in `.cache/huggingface`, not tracked in Git.
- Frozen bundle SHA256:
  `2cfa3e8d43973894c98db27b1361f2d4292b626b33f4ab4cd5164a4b40272a86`.

Full-suite command (PowerShell):

```powershell
$env:HF_HOME = 'D:/ai-image-detection/.cache/huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RUN_MODEL_INTEGRATION = '1'
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Final browser smoke run ID: `116d65d3149e`. Its results and local export are
git-ignored runtime artifacts, not submitted experimental benchmarks. The
server-side export fallback ensures files are saved even when a browser does
not expose its download-completion event.

## Review boundary

This is implementation verification, not independent teammate approval.
Calibration fitting, formal selective-risk guarantees, bootstrap intervals,
full held-out evaluation data and paper writing remain separate research work.
The tool supports those workflows through reproducible scores and metadata;
it does not claim to have completed them.

## Main integration recheck — 2026-11-22

Integrated `origin/main` at `4ad12cd` into the YR branch. The only merge
conflict was in `docs/CONTRIBUTION_LOG.md`; both BK's merged contribution
and YR's pending contribution were retained under their respective headings.

- Full suite with offline real-model integration: **38 tests, 36 pass,
  2 fail, no skips or errors**. Local HTTP access was enabled for server tests.
- All **16 interactive-system tests pass**.
- The two failures remain the existing real-PNG reference-score discrepancy:
  observed `0.6548326212044098`, reference `0.6502269765005974`, tolerance
  `0.0005`. This is the same result observed before the merge.
- `scripts/check_ablation_paper_v1.py` passes its six-row consistency check.
- `node --check web/test-system/app.js` and `git diff --check` pass.

This recheck covers automated integration; it is not a new browser acceptance
run or an independent review. The branch remains an initial v0.1 release.
