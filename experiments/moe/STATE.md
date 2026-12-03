# MoE Exploration State

## Workspace

- Source repository: `/Users/zhangjintong/HKUST/ai-image-detection`
- Isolated worktree: `/Users/zhangjintong/HKUST/.worktrees/ai-image-detection-moe-gate-v1`
- Branch: `research/moe-gate-v1`

## Completed

- Leakage-safe score contracts.
- Generator-isolated WildFake OOF scores.
- Label-stratified OpenFake OOF scores.
- Fixed, global, score-stacking and residual-logistic candidates.
- Coverage-risk curves and family bootstrap.
- Joint feature-concatenation controls.
- Provisional score-only gate artifact and validation report.
- Deterministic MLP gate implementation; no full MLP sweep yet.

## Current Evidence

- Full suite: 135 passed, 2 skipped, 54 subtests.
- Score-only residual gate does not beat global weight by the predeclared margin.
- Domain-balanced joint classifier has higher macro TPR at 1% FPR but lower macro AUROC.

## Final Experiment

- Raw WildFake image download stalled at the Hugging Face provider and was stopped.
- Exact pixel-quality extractors remain implemented for future use.
- Complete cached spectral statistics were used as explicit quality proxies.
- Five OOF seeds were run.
- WildFake, OpenFake core, OpenFake Reddit, CIFAKE, Synthbuster+ and StyleGAN3 external tests were evaluated.
- Final decision: `KEEP_CLIP_ONLY`.

## Hard Boundaries

- Never use WildFake test, OpenFake core_test or Reddit for fitting or hyperparameter selection.
- Do not call the score-only artifact the final reliability gate.
- Do not promote the MLP because the logistic gate has not cleared the simplicity gate.
