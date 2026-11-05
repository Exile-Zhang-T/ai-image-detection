# WildFake Research Snapshot

This directory is a versioned snapshot of the November 2 exploration:

- `scripts/`: extraction, evaluation, controls, and verification scripts;
- `results/`: result JSON files, including subsequent corrections;
- `kaggle_notebooks/`: Kaggle extraction and diffusion-pilot source;
- `docs/`: the research log, findings, data protocol, synthesis, decisions, and
  mechanism registry.

Use `docs/RESEARCH_HANDOFF.md` from the repository root for the entry point,
checksums, protocols, and result map.

**Correction:** `results/wildfake_lorso.json` is superseded by
`results/wildfake_lorso_corrected_5seed.json`. The old LORSO mask leaked the
held-out real source into fitting. See
`docs/CORRECTIONS_2026-11-05.md`.

The large feature caches are intentionally external. Their private Kaggle
dataset ID and all expected checksums are recorded in
`artifacts/manifests/wildfake-30k.json`.
