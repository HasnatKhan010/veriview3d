"""Decode capture photos in their displayed orientation for local checks/storage."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def decode_oriented_8bit(data: bytes, *, max_pixels: int = 36_000_000) -> np.ndarray:
    """Return an 8-bit OpenCV grayscale/BGR/BGRA image with EXIF orientation applied."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > max_pixels:
                raise ValueError(f"Decoded image exceeds {max_pixels} pixels")
            if source.mode.startswith("I") or source.mode == "F":
                raise ValueError("Only 8-bit grayscale, RGB and RGBA images are supported")
            oriented = ImageOps.exif_transpose(source)
            if oriented.mode == "P":
                oriented = oriented.convert("RGBA" if "transparency" in oriented.info else "RGB")
            elif oriented.mode == "LA":
                oriented = oriented.convert("RGBA")
            elif oriented.mode == "1":
                oriented = oriented.convert("L")
            if oriented.mode not in {"L", "RGB", "RGBA"}:
                raise ValueError("Only grayscale, RGB and RGBA images are supported")
            pixels = np.asarray(oriented)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Input is not a readable image") from error
    if pixels.ndim == 2:
        return pixels
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR if pixels.shape[2] == 3 else cv2.COLOR_RGBA2BGRA)
