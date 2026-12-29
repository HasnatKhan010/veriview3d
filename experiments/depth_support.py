"""Depth reliability from input masks, measured support and local depth jumps."""
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter


def carving_margin(depth, measured, masks, *, inner=.004, outer=.025):
    """Leave more slack at occlusion edges and where depth came from hole filling."""
    if not 0 <= inner <= outer:
        raise ValueError('Invalid depth margins')
    if depth.shape != measured.shape or depth.shape != masks.shape or depth.ndim != 3:
        raise ValueError('Expected aligned depth, support and mask stacks')
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError('Invalid depth')
    good = (measured > 0) & (depth > 0) & masks.astype(bool)
    near = np.stack([distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] for m in good])
    kernel = (1, 5, 5)
    span = maximum_filter(depth, kernel) - minimum_filter(depth, kernel)
    confidence = np.clip(near / 6, 0, 1) * np.exp(-np.square(span / .035))
    return (outer - (outer - inner)*confidence).astype(np.float32)
