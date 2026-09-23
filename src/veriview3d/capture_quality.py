"""First-pass image checks for a sparse-view capture session.

These checks cannot establish that the camera moved around the object or that
3D reconstruction will succeed. Thresholds are provisional pilot defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PhotoReport:
    path: str
    width: int
    height: int
    blur_score: float
    foreground_fraction: float
    dark_fraction: float
    bright_fraction: float
    hash_hex: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Empty image: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def _dhash(gray: np.ndarray) -> int:
    reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = reduced[:, 1:] > reduced[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def assess_photos(paths: list[Path], *, allow_partial: bool = False) -> dict:
    """Return a JSON-ready report; final submission needs four or five photos."""
    if not 0 <= len(paths) <= 5 or (not allow_partial and len(paths) < 4):
        raise ValueError("Provide exactly four or five photos of one subject")

    reports: list[PhotoReport] = []
    hashes: list[int] = []
    for path in paths:
        image = _read_image(path)
        height, width = image.shape[:2]
        if image.ndim == 2:
            gray = image
            visible = np.ones((height, width), dtype=bool)
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
            visible = image[:, :, 3] > 128
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            visible = np.ones((height, width), dtype=bool)
        foreground_fraction = float(np.mean(visible))
        # An alpha background is absent information, not dark exposure.
        assessed_gray = np.where(visible, gray, 127).astype(np.uint8)
        # Comparable provisional blur score at a fixed width.
        scale = 640 / width
        resized = cv2.resize(
            assessed_gray,
            (640, max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        blur = float(cv2.Laplacian(resized, cv2.CV_64F).var())
        dark = float(np.mean(gray[visible] <= 8)) if visible.any() else 0.0
        bright = float(np.mean(gray[visible] >= 247)) if visible.any() else 0.0
        photo_hash = _dhash(assessed_gray)
        warnings: list[str] = []

        if min(width, height) < 720:
            warnings.append("low_resolution")
        if foreground_fraction < 0.05:
            warnings.append("subject_too_small_or_mask_empty")
        if blur < 70:
            warnings.append("possible_blur_or_low_texture")
        if dark > 0.30:
            warnings.append("large_dark_region")
        if bright > 0.30:
            warnings.append("large_bright_region")
        for earlier_index, earlier_hash in enumerate(hashes, start=1):
            if _hamming(photo_hash, earlier_hash) <= 4:
                warnings.append(f"visually_similar_to_photo_{earlier_index}")
                break

        reports.append(
            PhotoReport(
                path=str(path),
                width=width,
                height=height,
                blur_score=round(blur, 2),
                foreground_fraction=round(foreground_fraction, 4),
                dark_fraction=round(dark, 4),
                bright_fraction=round(bright, 4),
                hash_hex=f"{photo_hash:016x}",
                warnings=tuple(warnings),
            )
        )
        hashes.append(photo_hash)

    return {
        "status": (
            "awaiting_more_photos" if len(reports) < 4 else
            "review" if any(photo.warnings for photo in reports) else "provisionally_accepted"
        ),
        "photo_count": len(reports),
        "photos": [photo.to_dict() for photo in reports],
        "limitations": [
            "The checker does not verify that photos show the same subject.",
            "The checker does not measure camera overlap or 3D coverage.",
            "Thresholds are provisional and require pilot calibration.",
        ],
    }
