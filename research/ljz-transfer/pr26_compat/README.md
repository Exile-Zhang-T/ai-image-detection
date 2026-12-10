# Pinned PR #26 compatibility overlay

Five Python files copied from the locally validated PR #26 snapshot at `b6ffd1ed92c4beb48be46be8ad103ec680a1963d`. These are research runtime inputs, not changes to production `src/`, `scripts/`, or `tests/`.

`../prepare_runtime.py` overlays these onto base `263588f33227357c4a035dce72548333b7f08465` under ignored `../.runtime/`. The evaluated `system.py` and `adaptation.py` are checked against the original run's SHA-256 values. All packaged Python hashes are recorded in `../package_provenance.json`.
