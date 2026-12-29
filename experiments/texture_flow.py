"""Bounded input texture registration in the projected surface frame."""

import cv2
import numpy as np


def sample(image, xy):
    return cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def align_texture(render, photo, mask, alpha, limit=4.0):
    """Sample the input at render->photo coordinates. Reject uncertain correspondences."""
    h, w = mask.shape
    if (
        render.shape != (h, w, 3)
        or photo.shape != render.shape
        or alpha.shape != (h, w)
        or mask.dtype != bool
        or min(w, h) < 64
    ):
        raise ValueError("Expected aligned RGB, boolean mask and coverage")
    if not (0 < limit <= 8) or not all(np.isfinite(x).all() for x in (photo, render, alpha)):
        raise ValueError("Invalid texture or displacement bound")
    foreground = mask & (alpha > 0.95)
    inner = cv2.erode(foreground.astype("uint8"), np.ones((7, 7), "uint8")).astype(bool)
    if not inner.any():
        return photo.copy(), np.zeros_like(alpha, dtype="float32")

    def gray(rgb):
        x = cv2.cvtColor(np.clip(np.rint(rgb * 255), 0, 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
        return np.where(foreground, x, 127).astype("uint8")

    ref, src = gray(render), gray(photo)
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = solver.calc(ref, src, None)
    reverse = solver.calc(src, ref, None)
    grid = np.indices((h, w), dtype="float32")[::-1].transpose(1, 2, 0)
    dest = grid + forward
    error = np.linalg.norm(forward + sample(reverse, dest), axis=2)
    length = np.linalg.norm(forward, axis=2)
    safe = inner & (sample(inner.astype("float32"), dest) > 0.999)
    safe &= (error <= 0.8) & (length <= limit)

    def residual(rgb):
        return cv2.GaussianBlur(np.abs(render - rgb).mean(axis=2), (7, 7), 1.4)

    improved = residual(photo) - residual(sample(photo, dest))
    accept = safe & (improved > 0.002)
    # Keep the identity map wherever a correspondence is unreliable.
    blend = np.minimum(1.0, np.maximum(improved, 0.0) / 0.012) * accept
    step = forward * blend[:, :, None].astype("float32")
    return sample(photo, grid + step), np.linalg.norm(step, axis=2)
