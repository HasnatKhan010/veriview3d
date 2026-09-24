"""Estimate photo support for sampled 3D points using masks and z-buffering.

The result is visibility on the supplied point cloud and camera estimates. It
does not measure shape accuracy or certify that unseen geometry is correct.
"""

from __future__ import annotations

import numpy as np


def point_view_support(
    points: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: np.ndarray,
    masks: list[np.ndarray],
    *,
    relative_depth_tolerance: float = 0.01,
) -> np.ndarray:
    """Return an N×V boolean visibility matrix in OpenCV camera convention.

    A point counts when it projects inside a foreground mask and lies within
    `relative_depth_tolerance * depth` of the closest point at that pixel.
    The z-buffer is formed from *all* projected points, including points outside
    the mask, so background or wrong geometry may occlude an object point.
    """
    xyz = np.asarray(points, dtype=np.float64)
    cameras = np.asarray(world_to_camera, dtype=np.float64)
    ks = np.asarray(intrinsics, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("points must be a nonempty Nx3 array")
    if cameras.ndim != 3 or cameras.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError("world_to_camera must have shape Vx3x4 or Vx4x4")
    views = len(cameras)
    if not views or ks.shape != (views, 3, 3) or len(masks) != views:
        raise ValueError("Provide one 3x3 intrinsic matrix and mask per camera")
    if not np.isfinite(xyz).all() or not np.isfinite(cameras).all() or not np.isfinite(ks).all():
        raise ValueError("Coordinates and camera matrices must be finite")
    if np.any(ks[:, 0, 0] <= 0) or np.any(ks[:, 1, 1] <= 0):
        raise ValueError("Focal lengths must be positive")
    if not 0 <= relative_depth_tolerance < 1:
        raise ValueError("relative_depth_tolerance must be in [0, 1)")

    support = np.zeros((len(xyz), views), dtype=bool)
    for view, (camera, k, raw_mask) in enumerate(zip(cameras, ks, masks, strict=True)):
        mask = np.asarray(raw_mask)
        if mask.ndim != 2 or not mask.size:
            raise ValueError("Each mask must be a nonempty HxW array")
        mask = mask.astype(bool)
        height, width = mask.shape
        transformed = xyz @ camera[:3, :3].T + camera[:3, 3]
        depth = transformed[:, 2]
        in_front = depth > 1e-8
        candidate = np.flatnonzero(in_front)
        if not len(candidate):
            continue
        normalized = transformed[candidate, :2] / depth[candidate, None]
        u = np.rint(k[0, 0] * normalized[:, 0] + k[0, 1] * normalized[:, 1] + k[0, 2]).astype(np.int64)
        v = np.rint(k[1, 0] * normalized[:, 0] + k[1, 1] * normalized[:, 1] + k[1, 2]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        candidate, u, v = candidate[inside], u[inside], v[inside]
        if not len(candidate):
            continue
        pixels = v * width + u
        nearest = np.full(height * width, np.inf)
        np.minimum.at(nearest, pixels, depth[candidate])
        visible = depth[candidate] <= nearest[pixels] + relative_depth_tolerance * nearest[pixels]
        support[candidate[visible & mask[v, u]], view] = True
    return support
