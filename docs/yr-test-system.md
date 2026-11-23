# YR Interactive Detection Lab

Owner: ZONG, Yiran [YR]. Branch: `member/yr/interactive-test-system`.

**Status: v0.1 — initial version, under active testing and development.**

这是交互式测试系统的初始版本，供团队试用与评审，尚非最终验收版本。
后续将继续测试和更新，包括核查参考图片分数差异、扩大真实图片与批量
实验覆盖、完善交互和结果导出，并根据团队反馈修复问题。
当前测试结果和已知限制见 `docs/yr-test-system-verification.md`；本次提交
不表示已完成全部研究评估或独立复现验收。

This work implements the team's robustness/calibration/limitations evaluation
interface before paper writing. It reuses JT's frozen model and LJ's inference
contract. It does not replace or retrain either backbone.

## Start

From the repository on Windows:

```powershell
./scripts/start_test_system.ps1
```

Or use the cross-platform entry point:

```sh
python scripts/test_system.py --cache-dir .cache/huggingface
```

Open <http://127.0.0.1:8765>. To use a different port, add `--port 8766`.
Use Python 3.10+. The interface, transforms and imported-score analysis require
only NumPy and Pillow. Real inference additionally requires the repository's
PyTorch/Transformers dependencies and the CLIP/DINO pretrained weights.

Weights are loaded offline by default. Explicit opt-in:

```powershell
./scripts/start_test_system.ps1 -AllowDownload
```

Alternatively add `--allow-download` to the Python command. Official weights:
`openai/clip-vit-base-patch32` and `facebook/dinov2-small`. The model bundle in
`artifacts/models/` contains probe parameters, not these backbone weights.
If your weights already exist in the normal Hugging Face cache, omit
`--cache-dir` from the Python command to use that cache. No model download is
triggered by opening the page or loading teaching examples.

## Four workspaces

1. **Image workbench**: drag/drop or choose up to 100 JPEG/PNG images, preview,
   assign ground-truth labels/source/split, run actual frozen inference. Unknown
   labels are valid for prediction but excluded from supervised metrics.
2. **Robustness**: compare clean against JPEG Q70/Q40, 50%/25% down/up-sampling,
   Gaussian blur radius 1.5/3.0, and Gaussian noise sigma 0.05 in [0,1] RGB.
   Noise uses NumPy PCG64 and an explicit seed. Corruptions precede the existing
   branch preprocessing. Transformed input is saved losslessly as PNG.
3. **Evaluation and calibration diagnostics**: filter condition/split/group;
   ROC/AUROC, FPR/TPR, confusion matrix, 10-bin reliability plot, ECE and Brier;
   threshold exploration, selective-coverage diagnostic and searchable errors.
4. **Records**: session history, JSON/CSV/Markdown export, model/configuration
   provenance and CSV import template. Reloading the page clears browser session
   state; reimport an exported JSON to resume analysis.

## Input and output contracts

CSV requires `sample_id` and `model_score`; fill the remaining fields whenever
known:

```csv
sample_id,filename,label,group,condition,split,model_score,model_version
image-001,real.jpg,real,ImageNet,clean,test,0.24,my-model
image-002,fake.png,ai,BigGAN,clean,test,0.93,my-model
```

JSON accepts either an array of rows or an object containing `rows`, optional
`threshold`, `model_version` and provenance. Labels: `real`/`0`, `ai`/`fake`/`1`,
or empty/`unknown`/null. Scores must be finite in [0,1]. Missing metadata is
explicitly `unspecified`, `未分组`, `clean`, or `test`; users must check those
defaults against their actual experiment. Import is not independent validation.

Each real job saves to `experiments/runs/test-system/<run-id>/`:

- `results.json`: rows, input SHA256 identities and metadata, model hash/version,
  threshold, seed, conditions, device, package versions, duration and errors.
- `<sha256>.input`: original file bytes, retained for reproducibility.
- `<sha256>_<condition>.png`: actual RGB input sent to `FrozenDetector`.

The run folder is git-ignored. It contains user images; do not commit it.
Exports are also saved under `experiments/runs/test-system/exports/<id>/`,
so they remain available even if the browser blocks the download dialog.
The server retains ten job records in memory; completed files remain on disk.
The browser's CSV export includes all rows matching its active filters (not only
the first 500 displayed rows). JSON preserves all rows and the analysis view.

## Evaluation protocol and limits

- Label 1 is AI. Decisions use **score > threshold**, matching the frozen model.
- Default threshold is the bundle's `0.8605600703803945`. Threshold exploration
  does not change saved original predictions or the checkpoint. Report exports
  distinguish baseline from exploratory thresholds. Imported data without a
  threshold uses the current frozen model's threshold only as a UI starting point.
- Conditions and splits are never pooled. The same sample ID cannot occur in
  multiple splits or with inconsistent labels, and sample/condition keys must
  be unique. Upload identities are SHA256 of original bytes. This detects exact
  duplicates, **not** perceptual duplicates or parent-source identity.
- Each group is evaluated on its own supplied labeled rows. A single-class
  generator/source group has no AUROC; it is not silently paired with a new real
  pool. Undefined denominators and single-class AUROC are null, not zero.
- AUROC uses tied-score ROC integration. Curves may be downsampled for display,
  while AUROC uses every score. ECE uses ten equal-width bins including score 1.
- ECE/Brier diagnose raw scores, not calibrated probabilities. The tool does not
  fit temperature/isotonic calibration. Calibration requires a separate labeled
  target-domain calibration set and untouched test data.
- Selective curves retain samples by absolute distance from the chosen threshold,
  including all tied margins. Distance is not calibrated uncertainty. This is a
  diagnostic on the displayed data, not an accepted deployment/rejection policy.
- No bootstrap confidence intervals or significance claims are produced. Small
  sample results and the two reference fixtures are smoke checks, not research
  evidence. Failed/cancelled jobs can have incomplete condition populations;
  compare counts and sample membership before claiming paired robustness.
- The teaching example is synthetic and visibly marked in UI and exports. It
  never runs as an inference fallback. Failed model loading produces an error,
  not invented predictions. Importing a teaching export preserves that marking.

## Local service and operational limits

Only `127.0.0.1` is bound. POST requests require a per-process token and valid
same-origin/Host checks. Static files are allowlisted; the API cannot read
arbitrary paths. Files are size/pixel bounded (12 MB, 16 million pixels), and
requests are bounded at 64 MB. Score imports support up to 50,000 rows,
32 conditions and 200 groups. One inference job runs at a time, with progress
polling and cooperative cancellation between image conditions. Model loading
and the current inference call cannot be interrupted immediately.

No external JS/CDN, analytics, web framework, npm install, or build step is used.
This is a local research server, not a multi-user production deployment.

## Verification

Actual acceptance results and the outstanding original golden-score discrepancy
are recorded in [the verification log](yr-test-system-verification.md).

```sh
python -m unittest tests.test_interactive_system -v
python -m unittest tests.test_inference_bundle tests.test_model_runner tests.test_predict_image -v
```

The new suite covers tied-score AUC against an independent pairwise reference,
strict threshold equality, missing classes/labels, calibration endpoint bins,
split/identity/label validation, no condition pooling, margin ties, deterministic
corruptions, image validation, same-origin/token checks, static routing, duplicate
uploads and asynchronous job persistence. Test-only fake features do not verify
backbone correctness; use the existing real fixture integration tests for that.

## Contribution boundaries

YR deliverables: `src/aidetect/eval/test_system.py`, `scripts/test_system.py`,
`scripts/start_test_system.ps1`, `web/test-system/`,
`tests/test_interactive_system.py`, and this guide.

Existing frozen model, preprocessing and CLI remain owned by their original
contributors. Before publication, have JT review metric/protocol semantics and
LJ review actual inference integration. Record the real commit/PR and reviewers
after review; this document does not claim a merged PR or external approval.
