# CLIP + DINOv2 Local Complementarity Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans`
> to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for
> tracking.

**Goal:** Produce a reproducible, leakage-safe audit showing where DINOv2's
local patch representation helps beyond CLIP and where CLIP + DINO fusion fails,
without removing the dual-encoder system from the project narrative.

**Architecture:** Add pure metric functions for error overlap and fixed-FPR
diagnostics, add a five-seed feature-space benchmark over aligned WildFake
caches, extend the frozen external evaluator with complementarity diagnostics,
then generate one report and figure from canonical JSON outputs.

**Tech Stack:** Python 3.12, NumPy, scikit-learn, Pillow, matplotlib, pytest,
existing frozen CLIP/DINO feature caches.

**Spec:** `docs/superpowers/specs/2026-12-03-clip-dino-local-audit.md`

## Global Constraints

- Primary metric: TPR at 1% FPR.
- Never use test rows for fitting, hyperparameter selection, or threshold
  selection.
- Keep CLIP-only, DINO-only, fixed fusion, concatenation, and learned gates in
  the comparison table.
- Every method comparison must use identical row sets.
- Do not claim a universal DINO gain from a pooled average alone.
- Do not describe JPEG or PNG container identity as a semantic detector signal.
- Preserve exact source-cache and artifact hashes in result JSON.
- Work only in `/Users/zhangjintong/HKUST/.worktrees/ai-image-detection-moe-gate-v1`
  on branch `research/moe-gate-v1`.

---

### Task 1: Add Fixed-FPR Complementarity Metrics

**Files:**

- Create: `src/aidetect/moe/complementarity.py`
- Create: `tests/test_moe_complementarity.py`

**Interfaces:**

- Produces:
  `threshold_at_fpr(labels, scores, *, target_fpr=0.01) -> float`
- Produces:
  `decision_complementarity(labels, baseline_ai, candidate_ai) -> dict`
- Produces:
  `complementarity_at_fpr(labels, baseline_scores, candidate_scores, *, target_fpr=0.01) -> dict`
- Consumes:
  binary labels with `0=Real` and `1=AI`, plus probability-like scores.

- [x] **Step 1: Write failing tests for exact error transitions**

```python
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.complementarity import decision_complementarity


def test_decision_complementarity_counts_fixes_and_regressions():
    labels = np.array([0, 0, 1, 1])
    baseline_ai = np.array([False, True, True, False])
    candidate_ai = np.array([False, False, True, True])

    result = decision_complementarity(labels, baseline_ai, candidate_ai)

    assert result["baseline_false_positives"] == 1
    assert result["baseline_false_negatives"] == 1
    assert result["candidate_false_positives"] == 0
    assert result["candidate_false_negatives"] == 0
    assert result["clip_missed_ai_fixed"] == 1
    assert result["clip_correct_real_regressed"] == 1
    assert result["net_error_reduction"] == 2
```

- [x] **Step 2: Run the test and verify it fails**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_complementarity.py::test_decision_complementarity_counts_fixes_and_regressions -q
```

Expected: import failure because `aidetect.moe.complementarity` does not exist.

- [x] **Step 3: Write failing tests for thresholding and aligned inputs**

```python
def test_threshold_at_fpr_does_not_exceed_target():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.90, 0.20, 0.10, 0.05, 0.80, 0.60, 0.30, 0.20])

    audit = complementarity_at_fpr(labels, scores, scores)

    assert audit["baseline_fpr"] <= 0.01
    assert audit["candidate_fpr"] <= 0.01
    assert audit["rows"] == 8


def test_complementarity_rejects_misaligned_arrays():
    labels = np.array([0, 1])
    with pytest.raises(ValueError, match="aligned"):
        complementarity_at_fpr(labels, np.array([0.2]), np.array([0.3, 0.4]))
```

- [x] **Step 4: Implement the pure metric module**

Implementation requirements:

- Validate one-dimensional aligned arrays.
- Require both labels in every call.
- Require finite scores.
- Use `sklearn.metrics.roc_curve` to select the operating threshold whose false
  positive rate is at most `target_fpr`.
- Decide AI with `score >= threshold`.
- Return counts and rates for fixed positives, fixed negatives, newly introduced
  false positives, newly introduced false negatives, and net error reduction.
- Return `None` for rate fields whose denominator is zero.

- [x] **Step 5: Run the focused tests and then the full test suite**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_complementarity.py -q
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python -m pytest -q
```

Expected: all focused tests pass; baseline suite remains green.

- [x] **Step 6: Commit**

```bash
git add src/aidetect/moe/complementarity.py tests/test_moe_complementarity.py
git commit -m "feat: add clip-dino complementarity metrics"
```

---

### Task 2: Implement Five-Seed Local Patch Benchmark

**Files:**

- Create: `src/aidetect/moe/local_audit.py`
- Create: `tests/test_moe_local_audit.py`
- Create: `scripts/audit_clip_dino_local_patch.py`

**Interfaces:**

- Produces:
  `evaluate_feature_spaces(clip_features, dino_mean_features, patch_statistics, labels, generators, conditions, *, seeds=(0, 1, 2, 3, 4), c_grid=(0.001, 0.01, 0.1, 1.0), bootstrap_draws=1000) -> dict`
- The returned dictionary contains:
  `methods[*].all_real_macro`, `methods[*].matched_real_macro`,
  `methods[*].per_seed`, `paired_deltas`, and `protocol`.
- CLI consumes the three WildFake caches and writes
  `experiments/local_audit/wildfake_patch_5seed.json`.

- [x] **Step 1: Write a failing integration-style test on synthetic arrays**

```python
from aidetect.moe.local_audit import evaluate_feature_spaces


def test_local_audit_keeps_all_required_comparators():
    result = evaluate_feature_spaces(
        clip_features,
        dino_mean_features,
        patch_statistics,
        labels,
        generators,
        conditions,
        seeds=(0,),
        c_grid=(0.1,),
        bootstrap_draws=10,
    )
    assert set(result["methods"]) == {
        "clip",
        "dino_mean",
        "dino_patch_stats",
        "fixed_mean",
        "clip_plus_dino_mean",
        "clip_plus_patch_stats",
    }
    assert result["protocol"]["uses_test_for_selection"] is False
```

- [x] **Step 2: Run the focused test and verify it fails**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_local_audit.py -q
```

Expected: import failure because the local-audit module does not exist.

- [x] **Step 3: Implement split, probe, and per-generator evaluation**

Implementation requirements:

- Use `aidetect.freeze.stratified_group_condition_split`.
- Use `aidetect.freeze.fit_probe`; select `C` on validation only.
- Treat label `1` as AI and label `0` as Real.
- Fit each feature space independently with the same split and C grid.
- Construct fixed mean fusion from the separately fitted CLIP and DINO mean-token
  scores.
- Evaluate each fake generator against all real test rows.
- Also compute a `matched_real` diagnostic by selecting each fake generator's
  nearest real-source centroid using CLIP features from the training split only.
- Report AUROC and TPR at 1% FPR per generator.
- Aggregate both the mean across fake generators and the standard deviation
  across split seeds.
- Add family-level paired bootstrap deltas versus CLIP for `all_real` and
  `matched_real`.
- Make the result JSON deterministic and JSON-serializable.

- [x] **Step 4: Add the CLI with explicit source paths and protocol metadata**

CLI flags:

```text
--clip-cache
--dino-cache
--out
--seeds
--bootstrap
```

The output must record:

```json
{
  "protocol": {
    "uses_test_for_selection": false,
    "split": "stratified_group_condition",
    "label_semantics": {"0": "real", "1": "ai"}
  },
  "sources": {
    "clip_sha256": "...",
    "dino_sha256": "..."
  }
}
```

- [x] **Step 5: Run focused and full tests**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_local_audit.py -q
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python -m pytest -q
```

Expected: all tests pass.

- [x] **Step 6: Commit**

```bash
git add src/aidetect/moe/local_audit.py scripts/audit_clip_dino_local_patch.py \
  tests/test_moe_local_audit.py
git commit -m "feat: add local patch feature audit"
```

---

### Task 3: Add a Canonical External CLIP/DINO Evaluator

**Files:**

- Create: `scripts/evaluate_clip_dino_complementarity.py`
- Modify: `tests/test_moe_evaluation.py`

**Interfaces:**

- Consumes:
  `aidetect.moe.complementarity.complementarity_at_fpr`
- Produces:
  `experiments/moe/clip_dino_external_audit.json`, where each external method
  entry contains `complementarity_vs_clip`.

- [x] **Step 1: Add a failing test for method-to-CLIP diagnostics**

```python
def test_external_style_report_contains_clip_error_transitions():
    labels = np.array([0, 0, 1, 1])
    clip = np.array([0.9, 0.2, 0.8, 0.1])
    fusion = np.array([0.2, 0.1, 0.9, 0.8])

    result = complementarity_at_fpr(labels, clip, fusion)

    assert set(result) >= {
        "baseline_threshold",
        "candidate_threshold",
        "baseline_fpr",
        "candidate_fpr",
        "clip_missed_ai_fixed",
        "clip_correct_real_regressed",
    }
```

- [x] **Step 2: Run the test and confirm the expected failure**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_evaluation.py::test_external_style_report_contains_clip_error_transitions -q
```

Expected: failure until the import and assertions are added.

- [x] **Step 3: Implement direct loaders for the canonical feature caches**

The CLI must read:

- WildFake: `l10`, plus `mean_tokens` from
  `wildfake_patch_features_corrected.npz`;
- OpenFakeTiny: `*_l10` and `*_dino` arrays for `core_test` and `reddit_test`;
- CIFAKE: `clip_l10`, `dino_patch_mean`, labels, and `clean_test` from
  `cifake_test_quality_features.npz`;
- Synthbuster+: `clip`, `dino`, `label`, and `source` from
  `data/external/synthbuster_features.npz`;
- StyleGAN3: `l10`, `mean_tokens`, `y`, and `path` from
  `stylegan3_features.npz`.

Run each cache through the same frozen exact-DINO-mean CLIP and DINO probes.
Reject misaligned labels, groups, or dimensions before scoring.

- [x] **Step 4: Build all external method scores**

Methods:

- `clip_only`;
- `dino_only`;
- `fixed_mean`;
- `global_weight`;
- `score_stacker`;
- `residual_gate`.

For every method other than `clip_only`, call:

For every method other than `clip_only`, call:

```python
complementarity_at_fpr(
    test["labels"],
    method_scores["clip_only"],
    method_scores[method],
)
```

Store the result as `complementarity_vs_clip` beside AUROC and TPR metrics.
Do not use external labels for fitting or method selection.

- [x] **Step 5: Run tests**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  -m pytest tests/test_moe_evaluation.py tests/test_moe_complementarity.py -q
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python -m pytest -q
```

Expected: all tests pass.

- [x] **Step 6: Commit**

```bash
git add scripts/evaluate_clip_dino_complementarity.py \
  tests/test_moe_evaluation.py
git commit -m "feat: add canonical clip-dino external audit"
```

---

### Task 4: Run Canonical Feature-Matched Experiments

**Files:**

- Generate: `experiments/moe/oof_scores_combined.json`
- Generate: `experiments/moe/oof_scores_combined.npz`
- Generate: `artifacts/models/moe_clip_expert_v1.npz`
- Generate: `artifacts/models/moe_dino_expert_v1.npz`
- Generate: `artifacts/models/moe_gate_v1_mean_score_only.npz`
- Generate: `experiments/moe/gate_selection_report_mean_score_only.json`
- Generate: `experiments/moe/clip_dino_external_audit.json`
- Generate: `experiments/local_audit/wildfake_patch_5seed.json`

**Interfaces:**

- Consumes the implemented audit functions.
- Produces the only JSON files used by the final report.

- [x] **Step 1: Build the combined exact-DINO-mean OOF score table**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  scripts/build_moe_combined_oof.py \
  --wildfake-quality experiments/moe/wildfake_quality_proxy.npz \
  --openfake-quality experiments/moe/openfake_quality_proxy.npz \
  --json-out experiments/moe/oof_scores_combined.json \
  --npz-out experiments/moe/oof_scores_combined.npz \
  --clip-artifact artifacts/models/moe_clip_expert_v1.npz \
  --dino-artifact artifacts/models/moe_dino_expert_v1.npz
```

Expected: finite predictions for every non-test row and no test rows in the OOF
table.

- [x] **Step 2: Fit the score-only reliability gate on non-test OOF rows**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  scripts/fit_moe_gates.py \
  --oof experiments/moe/oof_scores_combined.npz \
  --ignore-quality \
  --report-json experiments/moe/gate_selection_report_mean_score_only.json \
  --artifact-npz artifacts/models/moe_gate_v1_mean_score_only.npz
```

Expected: gate metrics are selected on validation rows; no external test file or
missing quality cache is read.

- [x] **Step 3: Evaluate the frozen experts and gate on six external tests**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  scripts/evaluate_clip_dino_complementarity.py \
  --gate artifacts/models/moe_gate_v1_mean_score_only.npz \
  --clip-expert artifacts/models/moe_clip_expert_v1.npz \
  --dino-expert artifacts/models/moe_dino_expert_v1.npz \
  --wildfake-clip /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/wildfake_features.npz \
  --wildfake-dino /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/wildfake_patch_features_corrected.npz \
  --openfake /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/openfake_tiny_features.npz \
  --cifake experiments/moe/cifake_test_quality_features.npz \
  --synthbuster data/external/synthbuster_features.npz \
  --stylegan3 /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/results/stylegan3_features.npz \
  --out experiments/moe/clip_dino_external_audit.json \
  --bootstrap 1000
```

Expected: six external tests, the same CLIP and DINO mean-token feature paths
used by the legacy detector, and no external labels used for fitting.

- [x] **Step 4: Run the five-seed local patch audit**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  scripts/audit_clip_dino_local_patch.py \
  --clip-cache /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/wildfake_features.npz \
  --dino-cache /Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/wildfake_patch_features_corrected.npz \
  --out experiments/local_audit/wildfake_patch_5seed.json \
  --seeds 5 \
  --bootstrap 1000
```

Expected: six methods, five seeds, per-generator metrics, matched-real
diagnostics, and paired deltas versus CLIP.

- [x] **Step 5: Validate result invariants**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python - <<'PY'
import json
from pathlib import Path

local = json.loads(Path("experiments/local_audit/wildfake_patch_5seed.json").read_text())
external = json.loads(Path("experiments/moe/clip_dino_external_audit.json").read_text())
assert local["protocol"]["uses_test_for_selection"] is False
assert set(local["methods"]) == {
    "clip", "dino_mean", "dino_patch_stats", "fixed_mean",
    "clip_plus_dino_mean", "clip_plus_patch_stats",
}
assert set(external["tests"]) == {
    "wildfake_test", "openfake_core_test", "openfake_reddit",
    "cifake_clean_test", "synthbuster_plus", "stylegan3",
}
print("audit artifacts validated")
PY
```

Expected: `audit artifacts validated`.

- [x] **Step 6: Commit generated manifests and small JSON results**

```bash
git add artifacts/models/moe_clip_expert_v1.npz \
  artifacts/models/moe_dino_expert_v1.npz \
  artifacts/models/moe_gate_v1_mean_score_only.npz \
  experiments/moe/oof_scores_combined.json \
  experiments/moe/gate_selection_report_mean_score_only.json \
  experiments/moe/clip_dino_external_audit.json \
  experiments/local_audit/wildfake_patch_5seed.json
git commit -m "exp: run canonical clip-dino local audit"
```

Do not commit the large `.npz` feature arrays.

---

### Task 5: Generate the Authoritative Figure and Report

**Files:**

- Create: `scripts/make_clip_dino_audit_figure.py`
- Create: `docs/figures/clip_dino_local_audit.png`
- Create: `docs/CLIP_DINO_LOCAL_AUDIT.md`
- Create: `presentation/CLIP_DINO_LOCAL_AUDIT_TALKING_POINTS.md`
- Modify: `docs/FINAL_RESULTS.md`
- Modify: `README.md`

**Interfaces:**

- Consumes the validated JSON files from Task 4.
- Produces one figure and one source-of-truth report.

- [x] **Step 1: Add a figure-generation script**

The figure has two panels:

1. external TPR at 1% FPR for CLIP, DINO, and fixed fusion;
2. WildFake patch audit macro TPR at 1% FPR for CLIP, DINO mean, patch
   statistics, fixed fusion, CLIP + mean concatenation, and CLIP + patch
   concatenation.

Use identical colors across panels, a white background, readable fonts, and
95% intervals or seed standard deviations where available.

- [x] **Step 2: Run the figure script and inspect the PNG**

Run:

```bash
PYTHONPATH=src /Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python \
  scripts/make_clip_dino_audit_figure.py \
  --local experiments/local_audit/wildfake_patch_5seed.json \
  --external experiments/moe/clip_dino_external_audit.json \
  --out docs/figures/clip_dino_local_audit.png
```

Expected: both panels render, labels do not overlap, and no value is invented.

- [x] **Step 3: Write the report with claim levels**

`docs/CLIP_DINO_LOCAL_AUDIT.md` must contain:

- one-paragraph Chinese conclusion;
- exact experiment protocol;
- external comparison table;
- local patch comparison table;
- CLIP-error recovery diagnostics;
- at least three limitations;
- a strict distinction between "better than fixed fusion" and "better than
  CLIP-only";
- no statement that JPEG/PNG format itself is a semantic signal.

Use one of these claim labels for each positive result:

```text
UNIVERSAL_GAIN
CONDITIONAL_GAIN
NO_STABLE_GAIN
NEGATIVE_OR_INCONCLUSIVE
```

- [x] **Step 4: Write presentation-ready dual-encoder talking points**

The talking points must preserve the pre narrative:

- the system uses frozen CLIP global features and frozen DINOv2 patch features;
- DINOv2 is included because local texture/structure could complement global
  semantics;
- fixed late fusion and learned weighting are both tested;
- the measured result determines whether DINO is retained universally or only
  for a named subgroup;
- CLIP-only fallback is a measured control, not a replacement for the project's
  research question.

Provide one Chinese and one English paragraph suitable for Q&A.

- [x] **Step 5: Update source-of-truth docs without overwriting prior evidence**

Add a dated section to `docs/FINAL_RESULTS.md` and a short link in `README.md`.
Do not replace the original GenImage CLIP + DINO positive result.

- [x] **Step 6: Run tests and verify rendered outputs**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python -m pytest -q
file docs/figures/clip_dino_local_audit.png
python3 - <<'PY'
from PIL import Image
im = Image.open("docs/figures/clip_dino_local_audit.png")
im.verify()
print(im.size)
PY
```

Expected: tests pass and the figure opens as a valid PNG.

- [x] **Step 7: Commit**

```bash
git add scripts/make_clip_dino_audit_figure.py \
  docs/figures/clip_dino_local_audit.png \
  docs/CLIP_DINO_LOCAL_AUDIT.md \
  presentation/CLIP_DINO_LOCAL_AUDIT_TALKING_POINTS.md \
  docs/FINAL_RESULTS.md README.md
git commit -m "docs: report clip-dino local complementarity"
```

---

### Task 6: Final Verification and Handoff

**Files:**

- Modify if needed: `docs/CLIP_DINO_LOCAL_AUDIT.md`
- Verify: all changed files

**Interfaces:**

- Produces a clean branch and a precise recommendation.

- [x] **Step 1: Re-run the complete test suite**

Run:

```bash
/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python -m pytest -q
```

Expected: zero failures and zero errors.

- [x] **Step 2: Verify repository state**

Run:

```bash
git status --short --branch
git log --oneline -8
```

Expected: branch `research/moe-gate-v1`, no unexpected modified files, and the
audit commits visible.

- [x] **Step 3: Re-read all result JSON and the report for overclaiming**

Check:

- external test sets were not used for selection;
- exact row counts and source hashes are preserved;
- CLIP-only and CLIP + DINO are both reported;
- no mixed DINO-variant comparison is presented as one controlled result;
- all positive claims identify the dataset and generator subgroup.

- [x] **Step 4: Report the final decision**

Choose exactly one:

```text
RETAIN_DUAL_ENCODER_UNIVERSALLY
RETAIN_DUAL_ENCODER_CONDITIONALLY
USE_CLIP_FALLBACK_FOR_UNKNOWN_DOMAIN
```

The rationale must follow the pre-registered decision rules. Keeping CLIP-only
as a fallback does not delete the CLIP + DINO comparison from the project.

- [x] **Step 5: Commit any final correction**

```bash
git add docs/CLIP_DINO_LOCAL_AUDIT.md
git commit -m "docs: finalize clip-dino audit decision"
```
