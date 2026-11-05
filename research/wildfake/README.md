# WildFake Research Snapshot

This directory is a versioned snapshot of the November 2 exploration:

- `scripts/`: extraction, evaluation, controls, and verification scripts;
- `results/`: 114 JSON result files;
- `kaggle_notebooks/`: Kaggle extraction and diffusion-pilot source;
- `docs/`: the research log, findings, data protocol, synthesis, decisions, and
  mechanism registry.

Use `docs/RESEARCH_HANDOFF.md` from the repository root for the entry point,
checksums, protocols, and result map.

The large feature caches are intentionally external. Their private Kaggle
dataset ID and all expected checksums are recorded in
`artifacts/manifests/wildfake-30k.json`.
