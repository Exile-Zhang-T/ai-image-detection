# Reproduction — ljz follow-up evidence, 2026-11-24

Use this PR branch in a disposable checkout. Production code, model artifacts, and `pre-v5-final` are not modified. Python 3.12 is required for the runtime preparation script. Original inference ran on macOS CPU with four Torch threads; Windows numerical discrepancies are deferred, not resolved.

## 1. Environment and pinned serving runtime

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python research/ljz-transfer/prepare_runtime.py
```

The preparation script extracts `src`, `scripts`, and `tests` from base `263588f33227357c4a035dce72548333b7f08465` into an ignored `.runtime/`. It overlays the five Python snapshots in `pr26_compat/`, taken from PR #26 commit `b6ffd1ed92c4beb48be46be8ad103ec680a1963d`. It verifies serving-source and model hashes against the original experiment's provenance. If the base object is missing in a shallow checkout, fetch that commit from origin first. No main-source overwrite is needed.

Recorded dependency versions and source/model hashes: `generalization/provenance.json`. `requirements.txt` supplies compatible dependency ranges rather than an exact environment lock. To match the recorded environment, pin versions from that JSON where available on the execution platform. Numerical agreement on another platform must be checked rather than assumed.

## 2. Fast audit without image downloads or model inference

```sh
.venv/bin/python research/ljz-transfer/review/analyze.py
.venv/bin/python research/ljz-transfer/analyze_generalization.py
.venv/bin/python research/ljz-transfer/verify_evidence.py
.venv/bin/python research/ljz-transfer/review/test_input_policy.py
.venv/bin/python research/ljz-transfer/.runtime/tests/test_target_adaptation.py
.venv/bin/python research/ljz-transfer/.runtime/tests/test_system_detector.py
```

This recalculates operating curves, ablations, Wilson intervals, coverage/risk, paired baseline intervals, and the new cross-source report from saved predictions. It verifies all 2,988 frozen profile decisions and the 1,506-row / 1,494-unique / 12-duplicate accounting. It does **not** count as independent model-inference replication. The `verification.json` file records checks on the original local run; `package_verification.json` records the packaged evidence audit.

## 3. Download the pinned public datasets and official backbones

```sh
.venv/bin/python research/ljz-transfer/prepare_runtime.py --download
```

The new evaluation uses 12 predeclared CommunityForensics shards (about 7.23 GB) and the earlier second dataset parquet (about 346 MB), plus backbone weights. Allow additional disk space for cache and decoded high-resolution images. CommunityForensics is for non-commercial research/education under the publisher's CC-BY-NC-SA-4.0 terms; cite its paper and source datasets if used in the presentation/report. Full dataset images and weights are not part of this PR.

All datasets are pinned by revision in the saved protocols. The final generalization set has 788 real and 706 AI images. Its systematic shard sampling is not representative of the entire 51,836-image benchmark; no FFHQ coverage was obtained. Training/perceptual overlap remains unverified.

## 4. Fresh full inference

Use a separate disposable checkout so the committed reference outputs remain available for comparison.

```sh
.venv/bin/python research/ljz-transfer/run_profile_validation.py
mv research/ljz-transfer/generalization/predictions.json research/ljz-transfer/generalization/predictions.reference.json
HF_HUB_OFFLINE=1 .venv/bin/python research/ljz-transfer/run_generalization.py
.venv/bin/python research/ljz-transfer/analyze_generalization.py
.venv/bin/python research/ljz-transfer/verify_evidence.py
```

`run_profile_validation.py` excludes the previous 200-image transfer cohort before deduplication/splitting, then uses seed 20261128 for 400 adaptation and 400 holdout images (200 per class in each). It uses PR #26 branch selection and Platt fitting. The primary conservative threshold is the 196th ordered adaptation-real score; the secondary is the empirical 5% quantile. This stage overwrites its outputs and does not resume.

`run_generalization.py` uses the two saved profiles without fitting on CommunityForensics. It resumes existing `predictions.json`, so move that file aside for genuine fresh inference. It uses original routing on identical normalized inputs and applies frozen profiles to the stored modern branch scores. The original local study separately verified actual `SystemDetector.predict(target_profile=...)` integration on all 400 holdout images and one CLI invocation. Generalization applies profiles directly; it is not an additional 1,494 target-profile CLI tests.

Expected primary threshold: `0.2906119996108207`; empirical threshold: `0.2066331591946319`. Check score and decision differences against committed reference outputs. The fast audit verifies internal consistency; it cannot prove the regenerated scores match the originals. Do not choose a new threshold from generalization test labels or report retuned results as untouched validation.

## Scope and presentation decision

These are exploratory research results, not a production release. The frozen modern-only configuration reduces false positives but loses substantial recall and reverses earlier branch rankings. Keep the existing presentation package unchanged unless @Exile-Zhang-T chooses otherwise. Possible use is a supplementary domain-shift / false-positive–recall tradeoff slide with sample sizes and limitations, rather than a claim of universally improved detection. PR #28 remains unmerged; Windows validation is deferred.
