# Decisions

Each entry records a fork in the road and why we took it.

## D1 — Reframe from pattern recognition to process identification

Earlier experiments showed that generator-specific features do not transfer
and that direction-geometry explanations are unstable. We therefore reframe
detection as identifying the image formation process.

Consequence: mechanisms should test properties of the process, not appearance.

## D2 — Three mechanisms instead of one

One mechanism is indistinguishable from a bad implementation. Three independent
stances (law, manifold, operator) give a chance to see which assumptions are
essential.

## D3 — Write falsification conditions first

Each mechanism document states what result would kill it. This prevents
post-hoc storytelling, which was a real risk in the earlier project.

## D4 — Do not count generic one-class detection as a new mechanism

User review correctly identified that fitting Gaussian/PCA/kNN densities on
the existing CLIP+DINO features repeats prior work. It was demoted to a
negative/control baseline. The active mechanism must introduce a new observable
or a new structural assumption, not just a new classifier head.

## D5 — Drop projective geometry after the three-shard screen

The line-field probe was implemented independently of CLIP and tested on
800 images/source in each of three shards. Geometry did not transfer: ADM and
GLIDE stayed near chance, while line count varied wildly across shards. The
line-shuffle and line-count controls were more informative than the proposed
VP-consistency signal. We keep the code as a reproducible negative result and
move on rather than tuning the feature until it passes.

## D6 — Depth measurements are not a scene-law detector

Depth–texture factorization produced a good seen-generator classifier but no
stable unseen-generator signal; on GLIDE its performance was matched by a
texture-related control, and ADM was near chance. The depth model is retained
as a measurement tool, not counted as a successful mechanism.

## D7 — Do not accept a response profile without the static ablation

The native response profile looked strong on ADM (0.859), but shared
canonicalization reduced it to 0.652 and the static descriptor was 0.671.
The response vector therefore did not add information. The active-probe
mechanism is retained as a test for benchmark confounds, not as a detector.

## D8 — Keep the exploratory operator result only after the shape audit

An early one-off operator-residual calculation produced suspiciously high
ADM/GLIDE numbers. Re-running through the formal split/evaluation code exposed
the discrepancy; the formal result is ADM 0.529 and is not used as a positive.
This is exactly why the logbook separates exploratory commands from frozen
protocols.

## D9 — Content matching is a control, not yet a rescue

A k-nearest-neighbour content-matching pilot raised the low-level response
profile on ADM from roughly 0.65 to 0.70, but it remained well below the CLIP
reference and did not alter the projective/depth/phase conclusions. We keep it
as evidence that content is a major confound, not as a new headline detector.
