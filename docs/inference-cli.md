# Single-image inference

This CLI depends on the frozen model and `FrozenDetector` from PR #4. Use
Python 3.10 or later and install the project requirements, then run:

```sh
python scripts/predict_image.py path/to/image.jpg
python scripts/predict_image.py path/to/image.png --model path/to/bundle.npz --device cpu
python -m unittest discover -s tests -v
```

CPU is the default; `--device mps` is optional. Backbone weights are loaded from
the local Hugging Face cache by default. To permit downloading missing weights,
add `--allow-download`. The bundle defaults to
`artifacts/models/clipdino_mean_latefusion_v1.npz` relative to the repository.
The output is JSON containing `model_score`, `threshold`, `prediction`,
`model_version` and `calibrated_probability` (currently null). The score is not
a calibrated probability. See `docs/MODEL_FREEZE.md` for its limits.

With the frozen bundle, fixtures, dependencies and cached backbone weights in
place, run `RUN_MODEL_INTEGRATION=1 python -m unittest discover -s tests -v`
to check the reference PNG and JPEG scores on CPU without network access.
