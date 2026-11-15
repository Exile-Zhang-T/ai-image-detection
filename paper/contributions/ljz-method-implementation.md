# Method and Implementation — Draft for Paper Integration

**Contributor:** `lijz0128`  
**Status:** Draft for team review. This text describes the frozen implementation and the single-image inference interface. The report lead should reconcile it with the final paper's scope, citations, results, and page limit.

## Method

### Frozen feature extraction

The detector combines two frozen visual encoders. The CLIP ViT-B/32 branch extracts the 768-dimensional CLS token from transformer layer 10. Before the CLIP image processor is applied, each image is converted to RGB, resized to 128 × 128 using Lanczos interpolation, and re-encoded as JPEG at quality 90. The DINOv2-small branch receives the native RGB image through its image processor and extracts the 384-dimensional mean of the final-layer patch tokens. The encoders remain frozen during probe training.

### Probe training and late fusion

Each feature branch uses its own standardization parameters and balanced L2-regularized logistic-regression probe. The regularization strength is selected on the validation split. The frozen configuration uses C = 0.01 for the CLIP branch and C = 1.0 for the DINO branch. The final score is the unweighted mean of the two branch scores:

```text
model_score = 0.5 × score_CLIP + 0.5 × score_DINO
```

The decision threshold is 0.8605600703803945, selected as the 99th percentile of validation real-image scores. A score strictly greater than the threshold is labeled `ai`; otherwise, it is labeled `real`. The reported `model_score` is not a calibrated probability. The frozen-model evaluation uses an in-distribution split and does not by itself establish cross-generator generalization.

## Implementation and Reproducibility

The single-image command-line interface (`scripts/predict_image.py`) accepts JPEG and PNG images, validates the input and model bundle, and calls the frozen detector. It returns a JSON object with `model_score`, `threshold`, `prediction`, `model_version`, and `calibrated_probability`, which remains null.

The runtime uses Python 3.10 or later and defaults to CPU. Backbone weights are loaded from the local Hugging Face cache; downloading missing weights requires explicit `--allow-download`. The frozen bundle contains the branch standardization and logistic-probe parameters and the threshold. The CLI reports errors for invalid inputs or unavailable model assets.

The repository includes smoke tests and two reference-image integration fixtures. In a combined environment after PR #4 was merged into the CLI branch, all 22 tests passed with CPU inference and `HF_HUB_OFFLINE=1`, including the JPEG and PNG reference checks. An independent clean-environment run by another team member has been requested and remains pending confirmation.

## Source files and editorial checks

- Model definition, preprocessing, threshold, and scope: [MODEL_FREEZE.md](../../docs/MODEL_FREEZE.md).
- Inference interface and run instructions: [inference-cli.md](../../docs/inference-cli.md).
- Runtime: [model_runner.py](../../src/aidetect/model_runner.py) and [predict_image.py](../../scripts/predict_image.py).
- Implementation contribution and validation: [PR #7](https://github.com/Exile-Zhang-T/ai-image-detection/pull/7).
- Before incorporation, the report lead should add appropriate CLIP and DINOv2 citations, reconcile this frozen WildFake implementation with the existing GenImage method text, and verify final terminology and numerical values against the frozen artifacts.
