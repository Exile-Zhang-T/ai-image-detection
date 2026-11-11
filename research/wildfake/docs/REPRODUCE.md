# Reproduction

Run `$PY scripts/verify_artifacts.py` after pulling caches to check row counts,
alignment, finiteness, StyleGAN3 class balance, and JSON integrity.

Use the existing project venv:

```sh
cd /Users/zhangjintong/HKUST
PY=/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/python
KAGGLE=/Users/zhangjintong/HKUST/ai-image-detection/.venv/bin/kaggle
```

The new low-level probes use a fixed **256x256, JPEG-Q90** working input so
their results are directly comparable within this exploration. The parent
project's main detector uses 128x128; the resolution difference is recorded in
the synthesis and is not treated as an unconfounded comparison.

**Storage note:** raw OpenFake parquet files, the 2.0GB StyleGAN3 zip, the
local `wildfake_subset` images and the large `raw_pixels_*` caches were
removed after their derived feature/result files were created. Re-download
those public datasets (or regenerate the raw pixel caches from the parent
data) before rerunning the corresponding extraction commands. The local
token cache used by the low-token pilot is also removed after the full replay;
the compact full-cache results remain. The retained `.npz` feature caches are
the compact artifacts needed for the analyses below.

## Main screens

```sh
# Projective geometry (3 shards, 800/source)
cd HKUST-CV/Uncharted
$PY scripts/projective_geometry.py --shards 0,1,2 --limit 800 \
  --out results/pg_3shard_800.npz
$PY scripts/eval_projective.py

# Transformation response (3 shards, 300/source, canonical input)
$PY scripts/response_spectroscopy.py --shards 0,1,2 --limit 300 --canonical \
  --out results/response_canon_3shard_300.npz
$PY scripts/eval_response.py \
  --cache results/response_canon_3shard_300.npz --shards 0,1,2 \
  --out results/response_eval_canon_3shard.json

# Depth factorization (3 shards, 300/source, canonical input)
$PY scripts/depth_factorization.py --shards 0,1,2 --limit 300 \
  --out results/depth_canon_3shard_300.npz
$PY scripts/eval_depth.py --cache results/depth_canon_3shard_300.npz \
  --out results/depth_eval_canon.json

# Phase, color, semantic-patch screens
$PY scripts/phase_congruency.py --shards 0,1,2 --limit 300 \
  --out results/phase_3shard_300.npz
$PY scripts/eval_phase.py --phase results/phase_3shard_300.npz \
  --response results/response_canon_3shard_300.npz
$PY scripts/color_factorization.py --shards 0,1,2 --limit 300 \
  --out results/color_3shard_300.npz
$PY scripts/eval_color.py --cache results/color_3shard_300.npz
$PY scripts/semantic_patch.py --shards 0,1,2 --limit 300 \
  --out results/semantic_3shard_300.npz
$PY scripts/eval_semantic.py --cache results/semantic_3shard_300.npz

# Operator algebra uses the canonical response cache
$PY scripts/operator_algebra.py \
  --cache results/response_canon_3shard_300.npz

# CLIP + process-family combination screen
$PY scripts/eval_combination.py

# Second-round counterfactual-view MLP screen
$PY scripts/counterfactual_consistency.py

# Second-round end-to-end pixel ResNet18 control
$PY scripts/deep_cnn_shards.py --limit 300 --seeds 5
$PY scripts/deep_cnn_shards.py --limit 800 --seeds 5 \
  --cache results/raw_pixels_3shard_800.npz \
  --out results/deep_cnn_3shard_800.json

# Second-round image-level counterfactual pair training
$PY scripts/counterfactual_pixels.py --limit 300 --seeds 5

# Multi-generator training and cross-shard validation
$PY scripts/extract_multigen.py --limit 300
$PY scripts/eval_multigen.py
$PY scripts/eval_multigen_crossshard.py
$PY scripts/extract_multigen.py --shard 1 --limit 300 \
  --sources real,biggan,adm,glide,vqdm \
  --out results/multigen_shard1.npz
$PY scripts/eval_multigen_shard1.py
$PY scripts/eval_leaveout_gen.py
$PY scripts/eval_multigen_shard2.py
$PY scripts/extract_multigen.py --shard 2 --limit 300 \
  --sources real,biggan,adm,glide,vqdm \
  --out results/multigen_shard2_features.npz
$PY scripts/eval_multigen_shard2_same.py
$PY scripts/extract_multigen.py --shard 1 --limit 300 \
  --sources midjourney --out results/multigen_mj_shard1.npz
$PY scripts/extract_multigen.py --shard 1 --limit 300 \
  --sources wukong --out results/multigen_wukong_shard1.npz
$PY scripts/eval_multigen_shard1_mj.py
$PY scripts/eval_multigen_shard1_to2_all.py
$PY scripts/eval_full_leaveout.py
$PY scripts/test_time_alignment.py
$PY scripts/calibration_shift.py
$PY scripts/shard_audit.py
$PY scripts/shard_adversarial.py
$PY scripts/random_reshard.py
$PY scripts/kaggle_genimage_features.py --limit 300 --version d2 \
  --out results/kaggle_genimage_features.npz
$PY scripts/kaggle_genimage_features.py --limit 2000 --splits train --version d2 \
  --out results/kaggle_train2000.npz
$PY scripts/eval_kaggle_leaveout.py
$PY scripts/kaggle_genimage_features.py --limit 300 --version d1 \
  --out results/kaggle_genimage_features_d1.npz
$PY scripts/eval_kaggle_leaveout.py \
  --cache results/kaggle_genimage_features_d1.npz \
  --out results/kaggle_leaveout_d1.json
$PY scripts/eval_kaggle_volume.py
$PY scripts/eval_kaggle_cross_container.py
$PY scripts/kaggle_ci.py
$PY scripts/extract_openfake.py \
  --train data/openfake/train-00000-of-00002.parquet \
  --train2 data/openfake/train-00001-of-00002.parquet \
  --test data/openfake/test-00000-of-00001.parquet \
  --out results/openfake_features_full.npz
$PY scripts/eval_openfake.py --cache results/openfake_features_full.npz

# Full OpenFake feature cache from the Kaggle GPU kernel
$KAGGLE kernels output exile86/uncharted-openfaketiny-features \
  -p kaggle_outputs -o
$PY scripts/prepare_openfake_cache.py \
  --kaggle kaggle_outputs/openfake_tiny_features.npz \
  --out results/openfake_features_kaggle.npz
$PY scripts/eval_openfake.py \
  --cache results/openfake_features_kaggle.npz \
  --out results/openfake_eval_kaggle.json
$PY scripts/eval_openfake_oneclass.py --seeds 3

# Spectral / noise-residual screen (PNG and JPEG90)
$PY scripts/extract_openfake_spectral.py \
  --train data/openfake/train-00000-of-00002.parquet \
          data/openfake/train-00001-of-00002.parquet \
  --test data/openfake/test-00000-of-00001.parquet
$PY scripts/eval_openfake_spectral.py --seeds 5
$PY scripts/extract_openfake_patch.py
$PY scripts/extract_openfake_patch.py --model facebook/dinov2-base \
  --out results/openfake_patch_base.npz
$PY scripts/eval_openfake_patch.py
$PY scripts/eval_openfake_patch.py --patch results/openfake_patch_base.npz \
  --out results/openfake_patch_base_eval.json
$PY scripts/eval_stylegan_to_openfake.py
$PY scripts/eval_openfake_calibration.py

# WildFake 26-generator external evaluation
$KAGGLE kernels output exile86/uncharted-wildfake-features \
  -p kaggle_outputs -o
$PY scripts/eval_wildfake.py --protocol seen --seeds 1 \
  --out results/wildfake_seen.json
$PY scripts/eval_wildfake.py --protocol logo \
  --out results/wildfake_logo.json
$PY scripts/eval_wildfake.py --protocol lorso --seeds 5 \
  --out results/wildfake_lorso_corrected_5seed.json
$PY scripts/wildfake_logo_ci.py
$PY scripts/eval_wildfake_representations.py
$PY scripts/eval_wildfake_gan_transfer.py
$PY scripts/eval_wildfake_disagreement.py
$PY scripts/analyze_wildfake_neighbors.py
$PY scripts/eval_wildfake_fewshot.py
$PY scripts/download_wildfake_subset.py \
  --groups styleGAN starGAN DF-GAN ffhq celebahq afhq --per-condition 30
$PY scripts/extract_patch_features.py
$PY scripts/extract_patch_features.py --canonical \
  --out results/wildfake_patch_features_canon.npz
$PY scripts/extract_patch_features.py --model facebook/dinov2-base \
  --out results/wildfake_patch_base.npz

# Early patch scripts below used overlapping real rows in train/test. They are
# retained as diagnostics only; cite numbers from eval_patch_proper_split.py.
$PY scripts/eval_wildfake_patch.py
$PY scripts/eval_patch_transfer_controls.py
$PY scripts/compute_clip_gate.py
$PY scripts/compute_clip_gate.py --canonical \
  --out results/wildfake_clip_gate_canon.npz
$PY scripts/eval_gated_mixture.py
$PY scripts/eval_patch_proper_split.py
$PY scripts/eval_patch_proper_split.py \
  --patch results/wildfake_patch_base.npz \
  --out results/wildfake_patch_base_proper.json
$PY scripts/eval_patch_proper_split.py \
  --patch results/wildfake_patch_features_canon.npz \
  --out results/wildfake_patch_canon_proper.json
$PY scripts/eval_patch_proper_split.py \
  --patch results/wildfake_patch_features_canon.npz \
  --gate results/wildfake_clip_gate_canon.npz \
  --out results/wildfake_patch_canon_gate_proper.json
$PY scripts/eval_patch_mean_proper.py
$PY scripts/eval_patch_cross_gan_proper.py
$PY scripts/eval_patch_cross_content_control.py
$PY scripts/extract_patch_tokens.py
$PY scripts/train_patch_attention.py
$PY scripts/extract_clip_patch_features.py
$PY scripts/eval_patch_proper_split.py \
  --patch results/wildfake_clip_patch_features.npz \
  --out results/wildfake_clip_patch_proper.json
$PY scripts/extract_genimage_patch.py
$PY scripts/extract_genimage_patch.py --model facebook/dinov2-base \
  --out results/genimage_patch_base.npz
$PY scripts/eval_genimage_patch.py
$PY scripts/eval_genimage_patch.py --patch results/genimage_patch_base.npz \
  --out results/genimage_patch_base_eval.json
$PY scripts/extract_genimage_mean.py
$PY scripts/eval_genimage_mean.py
$PY scripts/extract_genimage_clip_patch.py
$PY scripts/eval_genimage_patch.py \
  --patch results/genimage_clip_patch_features.npz \
  --out results/genimage_clip_patch_eval.json
$PY scripts/eval_patch_feature_groups.py
$PY scripts/eval_patch_spectral_combo.py
$PY scripts/analyze_patch_lowlevel.py
$PY scripts/extract_patch_layers.py
$PY scripts/eval_patch_layer_ablation.py

# Full 30k DINO patch-token cache on Kaggle CPU
$KAGGLE kernels push -p kaggle_notebooks/wildfake_patch
$KAGGLE kernels status exile86/uncharted-wildfake-patch-features
$KAGGLE kernels output exile86/uncharted-wildfake-patch-features \
  -p kaggle_outputs -o
# Correct the old horizontal-adjacency feature and merge it into the full cache.
$KAGGLE kernels push -p kaggle_notebooks/wildfake_patch_adjacency
$KAGGLE kernels output exile86/uncharted-wildfake-patch-adjacency \
  -p kaggle_outputs -o
$PY scripts/repair_patch_adjacency.py \
  --features kaggle_outputs/wildfake_patch_features.npz \
  --adjacency kaggle_outputs/wildfake_patch_adjacency.npz \
  --out kaggle_outputs/wildfake_patch_features_corrected.npz
$PY scripts/eval_wildfake_patch_full.py \
  --patch kaggle_outputs/wildfake_patch_features_corrected.npz \
  --out results/wildfake_patch_full_eval_corrected.json
$PY scripts/eval_wildfake_patch_full_multiseed.py --seeds 5 \
  --patch kaggle_outputs/wildfake_patch_features_corrected.npz \
  --out results/wildfake_patch_full_multiseed_corrected.json
$PY scripts/eval_wildfake_full_matched_controls.py --seeds 5 \
  --patch kaggle_outputs/wildfake_patch_features_corrected.npz \
  --out results/wildfake_full_matched_controls_corrected.json
$PY scripts/eval_wildfake_patch_ablation_full.py
$PY scripts/eval_mean_canon_subset.py
$PY scripts/eval_wildfake_to_openfake.py --seeds 3
$PY scripts/eval_wildfake_to_genimage_full.py --seeds 3
$PY scripts/eval_wildfake_full_cross_gan.py --seeds 5
$PY scripts/eval_wildfake_full_cross_source.py --seeds 5
$PY scripts/eval_wildfake_full_logo_condition.py --seeds 3
$PY scripts/eval_low_token_pilot.py
$PY scripts/eval_low_token_ranking_control.py
$PY scripts/eval_wildfake_full_router.py --seeds 3

# Independent StyleGAN3 face package
$PY scripts/extract_stylegan3_features.py
$PY scripts/eval_wildfake_to_stylegan3.py --seeds 3

# Canonical-input DINO mean-token cache (GPU)
$KAGGLE kernels push -p kaggle_notebooks/wildfake_dino_canon_mean
$KAGGLE kernels status exile86/uncharted-wildfake-dino-canon-mean
# CPU fallback; GPU may queue
$KAGGLE kernels push -p kaggle_notebooks/wildfake_dino_canon_mean_cpu
$KAGGLE kernels output exile86/uncharted-wildfake-dino-canon-mean-cpu \
  -p kaggle_outputs -o
$PY scripts/eval_wildfake_native_vs_canon_mean.py --seeds 5
$PY scripts/eval_wildfake_canon_matched_controls.py --seeds 5

# Full low-norm token cache (CPU because the GPU session quota is full)
$KAGGLE kernels push -p kaggle_notebooks/wildfake_dino_lowtoken_cpu
$KAGGLE kernels output exile86/uncharted-wildfake-dino-low-token-cpu \
  -p kaggle_outputs -o
$PY scripts/eval_wildfake_lowtoken_full.py --seeds 5
$PY scripts/extract_genimage_lowtoken_sample.py --n 200
$PY scripts/eval_lowtoken_to_genimage.py
$PY scripts/extract_progan_lowtoken_sample.py --n 200
$PY scripts/eval_lowtoken_to_progan.py

# WildFake 30k spectral extraction on Kaggle CPU
$KAGGLE kernels push -p kaggle_notebooks/wildfake_spectral
$KAGGLE kernels status exile86/uncharted-wildfake-spectral
$KAGGLE kernels output exile86/uncharted-wildfake-spectral \
  -p kaggle_outputs -o

# WildFake diffusion-prior residual pilot (public SD1.4 UNet)
$KAGGLE kernels push -p kaggle_notebooks/wildfake_diffusion
$KAGGLE kernels status exile86/uncharted-wildfake-diffusion-residual
$KAGGLE kernels output exile86/uncharted-wildfake-diffusion-residual \
  -p kaggle_outputs -o
$PY scripts/eval_wildfake_diffusion.py

# Real-vs-real and label-shuffle controls
$PY scripts/controls.py \
  --response results/response_canon_3shard_300.npz \
  --semantic results/semantic_3shard_300.npz
```

The full JSON/PNG-free result artifacts are in `results/`. The original
CLIP+DINO baseline and its controls remain in
`/Users/zhangjintong/HKUST/ai-image-detection/docs/`.
