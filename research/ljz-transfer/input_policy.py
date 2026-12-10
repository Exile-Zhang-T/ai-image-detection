"""Experimental input policy used by the ljz transfer evaluation."""
from pathlib import Path
from PIL import Image


def normalize_image(source: str | Path, destination: str | Path) -> None:
    """Preserve aspect ratio and cap the longest side at 2048 pixels.

    Pillow's decompression-bomb safeguards remain active. This policy is
    opt-in for the research runner and has no production approval.
    """
    with Image.open(source) as image:
        rgb = image.convert('RGB')
        rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        rgb.save(destination, format='PNG')
