"""Camera-preserving crop helpers for the NAVI real-object pilot."""

from __future__ import annotations

import math

import numpy as np


def quaternion_to_rotation(q: list[float]) -> np.ndarray:
    """Convert NAVI's [w, x, y, z] object-to-camera quaternion to R."""
    w, x, y, z = (float(value) for value in q)
    norm = w * w + x * x + y * y + z * z
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid camera quaternion")
    s = 2.0 / norm
    return np.array([
        [1 - s * (y*y + z*z), s * (x*y - z*w), s * (x*z + y*w)],
        [s * (x*y + z*w), 1 - s * (x*x + z*z), s * (y*z - x*w)],
        [s * (x*z - y*w), s * (y*z + x*w), 1 - s * (x*x + y*y)],
    ], dtype=np.float64)


def square_crop_bounds(mask: np.ndarray, side_scale: float = 1.5) -> tuple[int, int, int]:
    """Return (left, top, side), within image, enclosing a nonempty mask."""
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("Expected a nonempty two-dimensional object mask")
    if not math.isfinite(side_scale) or side_scale < 1:
        raise ValueError("side_scale must be finite and at least 1")
    height, width = mask.shape
    yy, xx = np.nonzero(mask)
    span = max(int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1))
    side = min(min(width, height), max(span, math.ceil(span * side_scale)))
    if span > side:
        raise ValueError("Object mask cannot fit in a square image crop")
    center_x = (int(xx.min()) + int(xx.max()) + 1) / 2
    center_y = (int(yy.min()) + int(yy.max()) + 1) / 2
    left = max(0, min(width - side, round(center_x - side / 2)))
    top = max(0, min(height - side, round(center_y - side / 2)))
    if not (left <= xx.min() and xx.max() < left + side and top <= yy.min() and yy.max() < top + side):
        raise ValueError("Object mask extends outside square crop")
    return left, top, side


def cropped_intrinsics(
    focal_px: float, original_width: int, original_height: int,
    left: int, top: int, side: int, output_size: int,
) -> np.ndarray:
    """Update a centered pinhole camera for a square crop and resize."""
    if focal_px <= 0 or side <= 0 or output_size <= 0:
        raise ValueError("Focal length and dimensions must be positive")
    scale = output_size / side
    focal = focal_px * scale
    cx = (original_width / 2 - left) * scale
    cy = (original_height / 2 - top) * scale
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float64)
