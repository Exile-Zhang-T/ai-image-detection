# Contribution Log

Every member should add a short entry after each substantive merged pull request.
Do not count whitespace-only changes or an upload performed by another member.

## Format

```text
YYYY-MM-DD | Member [TAG] | Branch | Commit/PR | Delivered artifact | Reviewer
```

## Entries

2026-11-05 | ZHANG, Jintong [JT] | `member/jt/model-freeze` | PR #4 (`266af9d`, `83b2943`, `4611012`, `0d068a3`, `6149d47`, `abf33f8`, `ef8b8cd`, `522bd5b`) | Packaged data module, frozen detector, runtime backend, reference fixtures, WildFake handoff, diffusion and LORSO corrections, cache-index alignment, Python floor, and paper-safe result map | Reviewer: LI, Jinzhang (`lijz0128`)

2026-11-11 | lijz0128 [ljz] | `member/ljz/inference-cli` | [PR #7](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7) (`7fad7c2`, `a91ee37`) | Single-image JPEG/PNG inference CLI, offline CPU integration tests, input validation, and usage documentation | Reviewer: Exile-Zhang-T

2026-11-18 | ZHANG, Bingkun [BK] | `member/bk/ablation` | [PR #3](https://github.com/Exile-Zhang-T/ai-image-detection/pull/3) (`0ba5d88`, `30d858e`, `b917f9a`, `af305bf`, `5a0be5b`, `22d13d5`, `0c1fb06`, `c65e078`, `7056564`; merge `454bc46`) | Ablation matrix and harness; Nov 9 pooled table; paper-v1 shard-0 table, figure and LaTeX insert; representation/provenance audit and checker | Reviewer: BAO, Jiacheng (`baobaowudi`) |

## Pending branch work (not merged)

2026-11-18 | ZONG, Yiran [YR] | `member/yr/interactive-test-system` | Implementation commit `134b178`; PR pending | Initial v0.1 interactive frozen-model evaluation system: image/batch inference, corruption previews and runs, ROC/calibration/threshold diagnostics, failure analysis, reproducible exports, 16 passing new tests and user guide (`docs/yr-test-system.md`); testing and updates will continue, including the reference-score discrepancy documented in `docs/yr-test-system-verification.md`; not a final acceptance release | Independent review pending (JT: protocol; LJ: inference)

## Audit rules

- Every member must use their own GitHub identity.
- Merge with a merge commit or rebase merge; do not squash away authors.
- A valid contribution has a concrete artifact, test, result table, figure,
  section, or review output.
- Final contribution statements must reference commit or pull-request URLs.
