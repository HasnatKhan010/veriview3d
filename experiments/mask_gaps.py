"""Identify clear lines of sight through narrow gaps in input silhouettes."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


def gap_clearance(mask, radius, padding):
    """Signed pixel clearance from a background pocket between foreground regions."""
    if mask.dtype != bool or mask.ndim != 2 or not 1 <= radius <= 64 or not 0 <= padding < radius:
        raise ValueError("Invalid mask or gap settings")
    size = 2 * radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    closed = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    pocket = (closed > 0) & (distance_transform_edt(~mask) > padding)
    if not pocket.any():
        return np.full(mask.shape, 32.0, dtype=np.float32)
    return (distance_transform_edt(~pocket) - distance_transform_edt(pocket)).astype(np.float32)


def trim_gaps(records, inputs, views, radius=24, padding=2, outside=None):
    """Remove only samples contradicted by an input line of sight."""
    if outside is not None and not 0 < outside <= 32:
        raise ValueError("Invalid outer mask tolerance")
    xyz = records["xyz"]
    rejected = np.zeros(len(records), dtype=bool)
    for mask, view, k in zip(inputs["masks"], views, inputs["prior"], strict=True):
        field = gap_clearance(mask, radius, padding)
        if outside is not None:
            field = np.minimum(field, outside - distance_transform_edt(~mask)).astype(np.float32)
        cam = xyz @ view[:, :3].T + view[:, 3]
        uv = (cam @ k.T)[:, :2] / cam[:, 2:].clip(0.001)
        x, y = uv.T
        visible = (cam[:, 2] > 0) & (x >= 0) & (x <= mask.shape[1] - 1)
        visible &= (y >= 0) & (y <= mask.shape[0] - 1)
        # OpenCV remap has a 32767-pixel dimension limit. Interpolate with SciPy.
        clearance = map_coordinates(field, (y, x), order=1, mode="nearest")
        rejected |= visible & (clearance < 0)
    if rejected.all():
        raise ValueError("Masks contradict the entire surface")
    return records[~rejected]
