"""Iterate image samples from Hugging Face parquet shards.

The GenImage mirrors store a single ``image`` column (all synthetic). ImageNet
validation shards store ``image`` plus an integer ``label`` (the ImageNet class).
We keep the class id as metadata so that content audits remain possible.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterator, Optional

import pyarrow.parquet as pq
from PIL import Image


@dataclass
class Sample:
    image: Image.Image
    label: int                      # 1 = AI-generated, 0 = real
    source: str
    index: int
    class_id: Optional[int] = None  # ImageNet class when available


def _to_image(value) -> Image.Image:
    if isinstance(value, dict):
        data = value.get("bytes")
        if data is None and value.get("path"):
            return Image.open(value["path"])
        return Image.open(io.BytesIO(data))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    if isinstance(value, Image.Image):
        return value
    raise TypeError(f"unsupported image cell type: {type(value)!r}")


def iter_parquet(
    path: str,
    source: str,
    label: int,
    limit: Optional[int] = None,
    offset: int = 0,
    batch_size: int = 64,
) -> Iterator[Sample]:
    """Yield samples from one parquet shard.

    Parameters
    ----------
    label:
        1 for synthetic shards, 0 for real shards.
    limit / offset:
        Applied after ``offset`` samples are skipped.
    """
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    has_class = "label" in names
    seen = 0
    emitted = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=["image"] + (["label"] if has_class else [])):
        images = batch.column("image")
        classes = batch.column("label") if has_class else None
        for i in range(batch.num_rows):
            if seen < offset:
                seen += 1
                continue
            seen += 1
            class_id = None
            if classes is not None:
                try:
                    class_id = int(classes[i].as_py())
                except Exception:
                    class_id = None
            try:
                image = _to_image(images[i].as_py())
            except Exception:
                # A small number of shard rows contain undecodable bytes.
                continue
            yield Sample(
                image=image,
                label=label,
                source=source,
                index=seen - 1,
                class_id=class_id,
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                return
