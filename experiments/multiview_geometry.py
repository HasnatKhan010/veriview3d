"""Build centered world coordinates from input predictions and masks only."""

import cv2
import numpy as np


def normalize(poses, intrinsics, depths, confidence, masks):
    n = len(poses)
    if n not in (4, 5) or poses.shape != (n, 3, 4) or intrinsics.shape != (n, 3, 3):
        raise ValueError("Expected four or five calibrated cameras")
    if (
        depths.shape != (n, 512, 512)
        or masks.shape != depths.shape
        or confidence.shape != depths.shape
    ):
        raise ValueError("Unaligned image stacks")
    if (
        not np.isfinite(poses).all()
        or not np.isfinite(intrinsics).all()
        or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)
        or np.any(np.abs(np.linalg.det(intrinsics)) < 1e-8)
    ):
        raise ValueError("Invalid calibration")
    xyz, selected = [], []
    for view, k, z, c, m in zip(poses, intrinsics, depths, confidence, masks):
        interior = cv2.erode(m.astype("uint8"), np.ones((5, 5), np.uint8)).astype(bool)
        valid = interior & np.isfinite(z) & (z > 0) & np.isfinite(c)
        if valid.sum() < 64:
            raise ValueError("Insufficient foreground depth")
        valid &= c >= np.percentile(c[valid], 20)
        y, x = np.where(valid)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
        xyz.append((rays * z[valid, None] - view[:, 3]) @ view[:, :3])
        selected.append(np.where(valid, z, 0))
    lo, hi = np.percentile(np.concatenate(xyz), [0.5, 99.5], axis=0)
    center = (lo + hi) / 2
    scale = np.max(hi - lo)
    if not np.isfinite(scale) or scale < 1e-7:
        raise ValueError("Collapsed point cloud")
    cameras = poses.astype(float).copy()
    cameras[:, :, 3] = (poses[:, :, :3] @ center + poses[:, :, 3]) / scale
    extent = (hi - lo) / (2 * scale) + 0.14
    return cameras, np.stack(selected) / scale, np.stack((-extent, extent))
