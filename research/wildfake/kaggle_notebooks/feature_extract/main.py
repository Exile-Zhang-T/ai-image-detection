"""Kaggle-side CLIP-L10 + DINO feature extraction for OpenFakeTiny."""

from __future__ import annotations

import os

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
)


def canon(image):
    return image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dmodel = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()

    out = {}
    for config, split in (("core", "train"), ("core", "validation"),
                          ("core", "test"), ("reddit", "test")):
        print("loading", config, split, flush=True)
        ds = load_dataset("ComplexDataLab/OpenFakeTiny", config, split=split)
        key = f"{config}_{split}"
        clips, dinos, labels, models, prompts = [], [], [], [], []
        for i, row in enumerate(ds):
            im = canon(row["image"])
            ci = cproc(images=[im], return_tensors="pt")
            ci = {k: v.to(device) for k, v in ci.items()}
            di = dproc(images=[im], return_tensors="pt")
            di = {k: v.to(device) for k, v in di.items()}
            with torch.inference_mode():
                co = cmodel(**ci, output_hidden_states=True)
                do = dmodel(**di)
            clips.append(co.hidden_states[10][:, 0].cpu().numpy()[0])
            dinos.append(do.last_hidden_state[:, 1:].std(1).cpu().numpy()[0])
            labels.append(1 if str(row["label"]).lower() in ("real", "1") else 0)
            models.append(str(row.get("model", "")))
            prompts.append(str(row.get("prompt", "")))
            if (i + 1) % 200 == 0:
                print(key, i + 1, flush=True)
        out[key + "_l10"] = np.asarray(clips, dtype=np.float32)
        out[key + "_dino"] = np.asarray(dinos, dtype=np.float32)
        out[key + "_y"] = np.asarray(labels, dtype=np.int64)
        out[key + "_model"] = np.asarray(models)
        out[key + "_prompt"] = np.asarray(prompts)
        print("done", key, len(labels), flush=True)
    np.savez_compressed("openfake_tiny_features.npz", **out)
    print("wrote openfake_tiny_features.npz", os.path.getsize("openfake_tiny_features.npz"))


if __name__ == "__main__":
    main()
