# Fusion validation — completion progress

Status: **COMPLETE for the frozen protocol** (rerun on 2026-11-27, Asia/Shanghai).
Owner of the underlying experiment: `lijz0128`. This note records what was
outstanding on branch `codex/fusion-validation` and how it was closed.

## What was incomplete before this run

- `protocol.json` was frozen on 2026-11-24 and must never be overwritten.
- The 600 predeclared test offsets had been attempted, but
  `download_progress.json` / `download_manifest.json` were written while
  acquisition was still in flight. `REPORT.md` and `summary.json` therefore
  described a **43-image snapshot** ("Download complete: False; attempted
  78/600").
- `predictions.json` held 275 successful rows; 506 downloaded `.image` files
  were sitting unused in the ignored cache.
- Per `FUSION_EXPERIMENT.md`, the documented remaining step after download
  completion is exactly: rerun `infer`, then `report`. No retuning, no new
  sampling, no protocol change.

## What was done

```powershell
# 1. Fetch remote updates only (no test data change; main already level).
git fetch --all --prune --tags

# 2. Resume frozen inference over the cached images (incremental, resumable).
.venv/Scripts/python.exe research/ljz-transfer/optimize_fusion.py infer

# 3. Regenerate the frozen report from the completed predictions.
.venv/Scripts/python.exe research/ljz-transfer/optimize_fusion.py report

# 4. Verify protocol invariants and the packaged evidence audit.
cd research/ljz-transfer
../../.venv/Scripts/python.exe test_fusion_validation.py   # 4 tests OK
../../.venv/Scripts/python.exe verify_evidence.py           # passed
```

`infer` added 175 images (275 → 450) with **0 inference errors**; `report`
rewrote `REPORT.md` and `summary.json`; `environment.json` was refreshed with
recomputed source/model hashes. `protocol.json` was untouched — `freeze` was not
rerun, so selection, calibration and the 600 offsets remain as declared before
test access.

## Result of record

450 evaluated images (184 real / 266 AI) from 600 attempted offsets:
94 viewer `Scan size limit exceeded` failures, 56 exclusions (prior exact hash,
prior image name, or duplicate). 450 + 94 + 56 = 600.

| Policy | Accuracy | AI TPR | Real FPR | FPR Wilson 95% |
|---|---:|---:|---:|---|
| `original_router` | 63.78% | 51.50% | 8.70% | 5.42%–13.66% |
| `pr28_primary` | 54.00% | 23.31% | 1.63% | 0.56%–4.68% |
| `pr28_empirical` | 55.78% | 27.82% | 3.80% | 1.85%–7.64% |
| `legacy_conservative` | 49.33% | 14.66% | 0.54% | 0.10%–3.01% |
| `modern_conservative` | 55.78% | 27.82% | 3.80% | 1.85%–7.64% |
| **`logit50_conservative`** (frozen primary) | 60.00% | 33.08% | 1.09% | 0.30%–3.88% |
| `logit50_empirical` | 63.56% | 41.35% | 4.35% | 2.22%–8.34% |

Paired comparison of the frozen primary against the PR #28 conservative profile,
conditional image bootstrap (2,000 draws):

- **TPR +9.77 pp**, 95% interval `[+5.64, +14.29]`; gained 31, lost 5 positive decisions.
- **FPR −0.54 pp**, 95% interval `[−1.63, +0.00]`; gained 0, lost 1 positive decision.

Read this as: on this frozen sample, low-FPR logit fusion recovers roughly ten
points of AI recall over the previous conservative profile without a
statistically meaningful false-positive change. It does **not** beat the
original router on all-input accuracy (60.00% vs 63.78%), because the router
accepts a much higher 8.70% FPR. Absolute recall (33.08%) remains low.

## Limits that still hold

- 94 missing offsets are the large-image rows the viewer refuses to scan, so
  missingness is size/source dependent. The 450 available images are **not** a
  representative sample of the benchmark and accuracy here is not
  full-benchmark performance.
- Source mix is skewed: LAION 303, RAISE 89, FFHQ 24, ImageNet 20, COCO 14 of
  450. Subgroups smaller than 20 AI images carry no weight in the selection
  objective; per-model rates for the 21 model labels are in `summary.json` and
  several are single-digit or zero-real.
- Historical macOS development scores versus fresh Windows CPU scores can drift;
  the calibration source dependence invalidates a universal IID FPR guarantee.
- Results are diagnostic after one frozen test. No test-label retuning, and this
  is target-benchmark adaptation, not improved zero-shot generalization.
- No production policy, model bundle, router or presentation artifact changed.

## Nothing here is a fresh independent experiment

Reusing the same frozen protocol and the same pinned dataset revision makes this
the completion of the declared run, not a second independent validation. A new
independent claim needs its own freeze, its own untouched offsets and its own
protocol file.

## Artifacts touched

- `fusion_validation/REPORT.md`, `summary.json` — regenerated from 450 rows.
- `fusion_validation/predictions.json`, `exclusions.json` — 450 rows / 150 exclusions.
- `fusion_validation/environment.json` — refreshed platform, dependency, source and model hashes.
- `fusion_validation/download_progress.json`, `download_manifest.json` — unchanged acquisition record, now complete (600/600 attempted).
- `protocol.json` — unchanged (frozen 2026-11-24).
