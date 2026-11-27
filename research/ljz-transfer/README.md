# External adaptation and generalization evidence

YR follow-up: [frozen low-FPR fusion experiment](FUSION_EXPERIMENT.md) compares
branches and logit fusion using separate selection/calibration data and fresh
Windows inference. Its completed results are kept under `fusion_validation/`;
[frozen protocol, never overwritten] `protocol.json`, [progress note](fusion_validation/PROGRESS.md)
for the 2026-11-27 completion run. On the frozen sample (450 images, 184 real /
266 AI, 0 inference errors) the selected 50:50 logit-fusion primary holds
**1.09% real FPR at 33.08% AI TPR** (60.00% accuracy), which is **+9.77 pp TPR**
over the PR #28 conservative profile (image-bootstrap 95% interval +5.64 to
+14.29) with no significant FPR change. The original router still scores higher
all-input accuracy (63.78%) only by accepting 8.70% FPR, and absolute recall
stays low. This is target-benchmark adaptation evidence, not a production policy
change; the reports below remain the original PR #28 evidence.

Owner: `lijz0128`. Base system: `263588f33227357c4a035dce72548333b7f08465`. PR #26 compatibility snapshot: `b6ffd1ed92c4beb48be46be8ad103ec680a1963d`.

The larger frozen evaluation does **not** support replacing the default router with a modern-only profile. Low-FPR adaptation reduces false alarms but loses substantial AI recall. Branch rankings reverse across datasets. This PR contains research code and evidence; production sources, model bundles, and the presentation tag are unchanged. Merge and presentation use remain decisions for @Exile-Zhang-T.

## Latest independent-source test

CommunityForensics, 12 predeclared systematically spaced shards: 1,506 rows, 1,494 unique images (788 real / 706 AI), 12 exact duplicates removed, zero inference failures. Zero exact-byte overlap with 1,160 previous external/adaptation images. No CommunityForensics fitting or threshold selection.

| Frozen policy | Accuracy | AI TPR | Real FPR | Abstentions |
|---|---:|---:|---:|---:|
| Original router, same 2048px input policy | 72.49% | 56.23% | 7.11% | 74 |
| Other-source empirical 5% profile | 65.53% | 30.88% | 3.43% | 0 |
| Other-source conservative profile | 63.32% | 25.35% | 2.66% | 0 |

The conservative profile's FPR Wilson interval is 1.75–4.04%, but clustered systematic sampling does not establish a universal population FPR guarantee. LAION alone has 21/491 false positives (4.28%). No FFHQ coverage was obtained. Labels are publisher-provided; training/perceptual overlap is unverified. Legacy AUROC is 0.8689 versus modern 0.7707 on this sample. See the report for fixed-branch ablations and sparse subgroup limitations.

## Evidence and reproduction

- [Reproduction commands and presentation scope](REPRODUCE.md): offline score audit, isolated runtime preparation, full fresh inference, dependencies, downloads, and expected thresholds.
- [Generalization report](generalization/REPORT.md): frozen cross-source evaluation, per-source/model groups, confidence intervals, and interpretation. [Predictions](generalization/predictions.json), [protocol](generalization/protocol.json), [provenance](generalization/provenance.json), [verification](generalization/package_verification.json).
- [TargetProfile validation](profile_validation/REPORT.md): 400 adaptation + 400 fresh same-dataset holdout images; actual target-profile serving integration and one CLI check. Primary FPR 3%, TPR 42.5% on the 400-image holdout. This is target-domain adaptation, not zero-shot transfer.
- [Response to six review issues](review/REPORT.md): corrected baseline CI labels, 1%/5%/10% development-FPR profiles, threshold curves, fixed-branch ablations, coverage/risk, Wilson intervals and >16 MP preprocessing regression tests.
- Historical pilot: [Mirage](mirage/REPORT.md), [second dataset](transfer/REPORT.md), [initial diagnostic](initial/REPORT.md). The original BA-selected threshold `0.01372787427365626` gave accuracy gains on those small tests but FPR 20% and 35%; it is not the recommended low-FPR configuration.

## Validation status

The packaged offline analysis and 2,988 frozen-profile decision checks pass. The isolated compatibility runtime passes 12 adaptation + 14 system unit tests, and preprocessing passes 2 regression tests. The packaged generalization runner completed an offline cached-output resume; full original inference was performed before relocation, so this resume is not a second independent inference run. Python syntax checks pass. Pinned compatibility snapshots preserve their original trailing blank lines; other whitespace checks pass.

Images, parquet downloads, backbone weights, temporary runtime files and caches remain outside Git. The resize policy is experimental and not production-approved. Windows discrepancy testing is deferred at the user's request. No merge is performed; the larger test should be treated as observed diagnostic evidence for future optimization, not reused as untouched validation after further tuning.
