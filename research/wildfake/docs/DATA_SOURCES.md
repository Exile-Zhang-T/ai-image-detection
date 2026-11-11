# Data Source Survey

Updated: 2026-10-18. Sizes are from provider metadata or file listings.

## Recommended sources

### OpenFakeTiny

- HuggingFace: `ComplexDataLab/OpenFakeTiny`
- Core: 5,000 images total (1,250 train / 1,250 validation / 1,250 test;
  the train parquet is split across two files); Reddit test: 1,250 images.
- Metadata: image, prompt, label, model, type, release_date.
- Download size: about 4.9 GB for all core+Reddit files.
- **Why useful:** modern generator families and prompt metadata; best place to
  test content/prompt matching and random re-sharding.
- Local status: full 2,500-image core train and 1,250-image test feature cache
  downloaded; pooled AUROC 0.9585 ±0.0048, seen-family 0.965, genuinely new
  family 0.904, Reddit OOD 0.824.
- The raw OpenFake parquet files were removed after feature extraction to
  save space; `results/openfake_*features*.npz` and the JSON reports remain.

### WildFake-Sample

- HuggingFace: `buxtcodes/WildFake-Sample`
- 30,000 images: 19,500 fake across 26 generators and 10,500 real from six
  real-image sources.
- Metadata: split, group, category, source, width/height, condition, family.
- Download files total roughly 9–10 GB.
- **Why useful:** broad generator-family coverage and a real external-domain
  stress test.
- Local status: 30,000-row CLIP+DINO feature cache downloaded and audited.
  Leave-one-generator-out macro AUROC 0.9346 ±0.0992; diffusion 0.963, GAN
  0.842, StyleGAN 0.532. The 30,000-image spectral and patch caches are
  complete; the patch-adjacency and canonical mean caches are corrected/
  complete, the low-token cache is complete and demoted after full replay,
  and the SD1.4
  diffusion-prior residual job is queued on GPU.
- The local raw WildFake shard and the 3,220-image subset were removed after
  feature extraction; `data/wildfake/manifest.csv` and the compact derived
  caches remain.

### Kaggle GenImage Conference

- Kaggle: `antorbosuantu/genimage-conference`
- About 1.17 GB, Apache-2.0.
- Access: anonymous `kagglehub.dataset_download` works for public data.
- **Why useful:** smaller GenImage-derived package for a quick independent
  package-level shard check.
- Local status: **downloaded and feature-audited**. 51,200 rows; eight
  generators (including SD v1.4/v1.5); explicit train/val/test; PNG and JPG96
  variants. The JPG96 variant was used for the external leave-one-generator-out
  experiment.
- Container control: PNG (`d1`) and JPEG96 (`d2`) variants both showed the
  same multi-generator gain; see `results/kaggle_leaveout.json` and
  `results/kaggle_leaveout_d1.json`.
- Cross-container test: training on one container and testing the other also
  retains the held-out-generator gains; see
  `results/kaggle_cross_container.json`.

### Kaggle real-vs-fake StyleGAN3 faces

- Kaggle: `troykueh/real-vs-fake-faces-stylegan3`.
- 20,000 images: 10,000 fake StyleGAN3 faces and 10,000 real faces, with a
  metadata CSV.
- Local feature cache: `results/stylegan3_features.npz` (CLIP L10, DINO
  aggregate, DINO mean-token). WildFake-trained transfer is only
  `.669/.686/.708` (CLIP/mean/fusion), while in-package random-split
  training reaches `.993/.973/.993`.
- The 2.0GB source zip was removed after extracting this cache.

## Other candidates

| source | approximate size | use |
|---|---:|---|
| Kaggle `cartografia/unbiased-tiny-genimage` | 2.5 GB | JPEG/resolution-bias-controlled subset |
| Kaggle `ngovanphuong2604/genimage-dataset` | 23.2 GB | larger GenImage mirror |
| Kaggle `vtphatt2/genimage-validation` | 25.4 GB | full validation split |
| Kaggle `yangsangtai/tiny-genimage` | 8.3 GB | compact GenImage subset |
| Kaggle `sanketghadge1/openfake-data-20k-img` | 3.9 GB | OpenFake 20k image package |
| HuggingFace `marco-willi/synthbuster-plus` | 20 GB | compressed/real-world stress test |
| HuggingFace `ComplexDataLab/OpenFake` | hundreds of GB | full OpenFake, not recommended locally |

## Server recommendation

Use Kaggle or Colab for **image decoding and feature extraction**, not for
storing all raw data. Extract frozen CLIP-L10 + DINO features and save a
single compact `.npz`/parquet feature table; download only that table and the
metadata to this machine. The classification and statistical audits are cheap.

Kaggle public dataset download works anonymously through `kagglehub`; running
a Kaggle notebook still requires a Kaggle account/API token. Do not upload
private data to a public notebook.

Private feature-extraction kernels created under `exile86`:

- `uncharted-openfaketiny-features`
- `uncharted-wildfake-features`
- `uncharted-wildfake-spectral` (CPU, 28 spectral features, 30k rows)
- `uncharted-wildfake-diffusion-residual` (GPU, public SD1.4 prior residual subset)
- `uncharted-wildfake-patch-features` (CPU, DINO patch-token features, 30k rows)
- `uncharted-wildfake-patch-adjacency` (GPU, corrected grid adjacency, 30k rows)
- `uncharted-wildfake-dino-canon-mean` (GPU, canonical mean-token cache)

They use Kaggle GPU and download public datasets there. Only feature caches
should be retrieved locally.

## Immediate integration order

1. Finish OpenFakeTiny train/test shards and audit model/label/prompt balance.
2. Finish WildFake manifest mapping and one or two image shards.
3. On Kaggle, extract CLIP/DINO features from those datasets if local raw
   image download becomes the bottleneck.
4. On this machine, run randomized re-sharding, leave-one-model-out, and
   calibration; then compare against GenImage.
