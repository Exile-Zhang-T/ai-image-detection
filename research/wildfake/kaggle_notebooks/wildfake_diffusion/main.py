"""Diffusion-prior residual pilot on a balanced WildFake subset.

For each image, encode to a 512x512 public SD1.4 latent, add noise at several
timesteps, and measure how well the frozen UNet predicts that noise. We also
decode a one-step latent reconstruction at t=300. The point is to test a
different measurement device, not to fit another classifier on CLIP features.
"""

from __future__ import annotations

import io
import os
import sys
import subprocess

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

REPO = "buxtcodes/WildFake-Sample"
FILES = [f"data/train-{i:05d}-of-00010.parquet" for i in range(10)]
TIMESTEPS = (100, 300, 500, 700)
LIMITS = {"styleGAN": 80, "starGAN": 80}
DEFAULT_LIMIT = 40


def ensure_diffusers():
    try:
        import diffusers  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers"])


def main():
    ensure_diffusers()
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = "cuda"
    # The SD2.1 repository is gated for accounts without an HF token. The
    # public SD1.4 checkpoint lets the prior-residual pilot run on Kaggle.
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    alphas = pipe.scheduler.alphas_cumprod.to(device)
    prompt_embeds, _ = pipe.encode_prompt("", device, 1, False)

    counts = {}
    cond_counts = {}
    selected = []
    global_index = 0
    for fname in FILES:
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["image_bytes", "split", "group", "condition"],
        ):
            for i in range(batch.num_rows):
                group = str(batch.column("group")[i].as_py())
                condition = str(batch.column("condition")[i].as_py())
                limit = LIMITS.get(group, DEFAULT_LIMIT)
                cap = max(1, limit // 14)
                key = (group, condition)
                if (counts.get(group, 0) < limit
                        and cond_counts.get(key, 0) < cap):
                    selected.append({
                        "index": global_index,
                        "group": group,
                        "condition": condition,
                        "y": 0 if str(batch.column("split")[i].as_py()).lower()
                        == "fake" else 1,
                        "bytes": batch.column("image_bytes")[i].as_py(),
                    })
                    counts[group] = counts.get(group, 0) + 1
                    cond_counts[key] = cond_counts.get(key, 0) + 1
                global_index += 1
        print("scanned", global_index, "selected", len(selected), flush=True)

    feats, ys, groups, conditions, indices = [], [], [], [], []
    for n, row in enumerate(selected):
        image = Image.open(io.BytesIO(row["bytes"])).convert("RGB")
        image = ImageOps.fit(image, (512, 512), method=Image.Resampling.LANCZOS)
        tensor = torch.from_numpy(
            np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        ).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float16)
        with torch.inference_mode():
            z0 = pipe.vae.encode(tensor).latent_dist.mean * pipe.vae.config.scaling_factor
            values = []
            recon_info = None
            for t in TIMESTEPS:
                generator = torch.Generator(device=device).manual_seed(
                    row["index"] * 1000 + t
                )
                eps = torch.randn(z0.shape, generator=generator, device=device,
                                  dtype=torch.float16)
                a = alphas[t]
                zt = torch.sqrt(a) * z0 + torch.sqrt(1 - a) * eps
                t_tensor = torch.tensor([t], device=device, dtype=torch.long)
                pred = pipe.unet(
                    zt, t_tensor, encoder_hidden_states=prompt_embeds
                ).sample
                values.extend([
                    float(F.mse_loss(pred.float(), eps.float())),
                    float((pred.float() - eps.float()).abs().mean()),
                    float(F.cosine_similarity(
                        pred.float().flatten(), eps.float().flatten(), dim=0
                    )),
                    float((pred.float() - eps.float()).mean()),
                ])
                if t == 300:
                    z0_hat = (zt - torch.sqrt(1 - a) * pred) / torch.sqrt(a)
                    recon_info = (
                        float(F.mse_loss(z0_hat.float(), z0.float())),
                        z0_hat,
                    )
            latent_mse, z0_hat = recon_info
            dec = pipe.vae.decode(
                z0_hat / pipe.vae.config.scaling_factor
            ).sample
            pixel_mse = float(F.mse_loss(
                dec.float().clamp(-1, 1), tensor.float()
            ))
            values.extend([latent_mse, pixel_mse])
        feats.append(values)
        ys.append(row["y"])
        groups.append(row["group"])
        conditions.append(row["condition"])
        indices.append(row["index"])
        if (n + 1) % 25 == 0:
            print("processed", n + 1, "/", len(selected), flush=True)

    features = np.asarray(feats, dtype=np.float32)
    # Add a normalized residual profile (same shape information, scale-free).
    mse_cols = features[:, [0, 4, 8, 12]]
    profile = mse_cols / (mse_cols.mean(1, keepdims=True) + 1e-8)
    features = np.c_[features, profile].astype(np.float32)
    out = {
        "features": features,
        "y": np.asarray(ys, dtype=np.int64),
        "group": np.asarray(groups),
        "condition": np.asarray(conditions),
        "index": np.asarray(indices, dtype=np.int64),
        "timesteps": np.asarray(TIMESTEPS, dtype=np.int64),
    }
    np.savez_compressed("wildfake_diffusion_residual.npz", **out)
    print("wrote", os.path.getsize("wildfake_diffusion_residual.npz"), flush=True)


if __name__ == "__main__":
    main()
