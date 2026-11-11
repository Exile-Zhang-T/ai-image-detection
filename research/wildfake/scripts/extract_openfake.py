"""Extract CLIP-L10 + DINO features from OpenFakeTiny parquet files."""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))


def canon(image: Image.Image) -> Image.Image:
    im = image.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def decode(value):
    if isinstance(value, dict):
        return Image.open(io.BytesIO(value["bytes"]))
    return Image.open(io.BytesIO(value))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--train2", default=None)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_features.npz"))
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    cmodel = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dmodel = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    arrays = {}
    split_paths = [("train", [args.train] + ([args.train2] if args.train2 else [])),
                   ("test", [args.test])]
    for split, paths in split_paths:
        ims, labels, models, prompts = [], [], [], []
        for path in paths:
            table = pq.ParquetFile(path)
            for batch in table.iter_batches(
                batch_size=16, columns=["image", "label", "model", "prompt"]
            ):
                for i in range(batch.num_rows):
                    row = {k: batch.column(k)[i].as_py() for k in batch.schema.names}
                    ims.append(canon(decode(row["image"])))
                    # Keep the convention used by every other experiment:
                    # y=1 means synthetic/fake, y=0 means real.
                    labels.append(0 if str(row["label"]).lower() in ("real", "0") else 1)
                    models.append(str(row.get("model", "")))
                    prompts.append(str(row.get("prompt", "")))
        clips, dinos = [], []
        for i in range(0, len(ims), 16):
            chunk = ims[i:i + 16]
            ci = cproc(images=chunk, return_tensors="pt")
            ci = {k: v.to(device) for k, v in ci.items()}
            di = dproc(images=chunk, return_tensors="pt")
            di = {k: v.to(device) for k, v in di.items()}
            with torch.inference_mode():
                co = cmodel(**ci, output_hidden_states=True)
                do = dmodel(**di)
            clips.append(co.hidden_states[10][:, 0].cpu().numpy())
            dinos.append(do.last_hidden_state[:, 1:].std(1).cpu().numpy())
        arrays[split + "_l10"] = np.concatenate(clips, 0)
        arrays[split + "_dino"] = np.concatenate(dinos, 0)
        arrays[split + "_y"] = np.asarray(labels)
        arrays[split + "_model"] = np.asarray(models)
        arrays[split + "_prompt"] = np.asarray(prompts)
        print("done", split, len(labels), flush=True)
    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
