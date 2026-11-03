# Single-image CLI scaffold

The frozen model and inference assets are pending. This scaffold validates input
and defines the output contract; it deliberately returns an error instead of a
prediction until a real backend is integrated.

```sh
python scripts/predict_image.py IMAGE --model MODEL_ASSET
python -m unittest discover -s tests -v
```

Pillow is required. JPEG and PNG are supported. The backend will run offline by
default; `--allow-download` is reserved for explicit opt-in when the real backend
is available. Successful output will include `model_score`, `threshold`,
`prediction`, `model_version`, and `calibrated_probability` (null until validated).
The label mapping and model version come from the frozen backend, not this scaffold.
