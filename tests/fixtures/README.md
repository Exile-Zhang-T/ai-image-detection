# Inference smoke-test fixtures

Both fixtures are 256x256 RGB crops generated from the first row of their
respective local benchmark cache:

- `real_imagenet_sample.png`: ImageNet validation shard 0, label `real`.
- `ai_biggan_sample.jpg`: GenImage BigGAN shard 0, label `ai`.

Expected output is stored in `expected_real.json` and `expected_ai.json`.
The score tolerance is `5e-4` to allow minor CPU/MPS numerical differences.

Run the full integration check with:

```bash
RUN_MODEL_INTEGRATION=1 python -m unittest discover -s tests -v
```

If Hugging Face weights are not cached, explicitly allow the first download:

```bash
RUN_MODEL_INTEGRATION=1 HF_ALLOW_DOWNLOAD=1 python -m unittest discover -s tests -v
```
