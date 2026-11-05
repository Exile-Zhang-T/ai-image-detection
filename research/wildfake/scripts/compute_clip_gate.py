"""Zero-shot CLIP face/object gate for the WildFake subset."""

from __future__ import annotations

import argparse
import io
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = [
    "a photo of a human face",
    "a photo of an animal face",
    "a photo of a person",
    "a photo of an animal",
    "a photo of an object",
    "a photo of a scene",
]
FACE_IDX = [0, 1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "data", "wildfake_subset"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_clip_gate.npz"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--canonical", action="store_true")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.root, "metadata.json")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    text = proc(text=PROMPTS, return_tensors="pt", padding=True)
    text = {k: v.to(device) for k, v in text.items()}
    with torch.inference_mode():
        t = model.get_text_features(**text).pooler_output
        t = t / t.norm(dim=-1, keepdim=True)
    scores = []
    for i in range(0, len(meta), args.batch):
        chunk = meta[i:i + args.batch]
        ims = []
        for x in chunk:
            im = Image.open(os.path.join(args.root, x["path"])).convert("RGB")
            if args.canonical:
                im = im.resize((128, 128), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
            ims.append(im)
        inp = proc(images=ims, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.inference_mode():
            im = model.get_image_features(**inp).pooler_output
            im = im / im.norm(dim=-1, keepdim=True)
            logits = 100.0 * im @ t.T
            probs = logits.softmax(-1)
            face = probs[:, FACE_IDX].sum(1)
        scores.extend(face.cpu().numpy().tolist())
        print("processed", min(i + args.batch, len(meta)), "/", len(meta), flush=True)
    out = {
        "row_idx": np.asarray([x["row_idx"] for x in meta], dtype=np.int64),
        "group": np.asarray([x["group"] for x in meta]),
        "condition": np.asarray([x["condition"] for x in meta]),
        "gate_face": np.asarray(scores, dtype=np.float32),
    }
    np.savez_compressed(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
