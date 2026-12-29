"""Explicit camera priors for unmodified, uncropped phone frames."""
import numpy as np


def long_edge_intrinsics(width, height, equivalent_mm, size=512):
    """Approximate 35mm-equivalent focal with a 36 mm long edge.

    Some phones use diagonal equivalence or crop digitally. This is a hypothesis
    to test, never a replacement for measured calibration.
    """
    if not all(np.isfinite(v) and v > 0 for v in (width, height, equivalent_mm, size)):
        raise ValueError("Invalid image size or 35mm-equivalent focal length")
    scale = size / max(width, height)
    w, h = round(width * scale), round(height * scale)
    fx = equivalent_mm * max(width, height) / 36
    return np.array([[fx * w / width, 0, (size - w) // 2 + w / 2],
                     [0, fx * h / height, (size - h) // 2 + h / 2],
                     [0, 0, 1]], dtype=np.float32)
