"""Six-neighbor hull boundary and approximate front-visible color initialization."""

import numpy as np


def boundary_voxels(occupied):
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.ndim != 3:
        raise ValueError('Expected a three-dimensional occupancy grid')
    padded = np.pad(occupied, 1)
    interior = occupied.copy()
    for axis in range(3):
        for delta in (0, 2):
            slices = [slice(1, size + 1) for size in occupied.shape]
            slices[axis] = slice(delta, delta + occupied.shape[axis])
            interior &= padded[tuple(slices)]
    return occupied & ~interior


def visible_input_colors(points, hull, cameras, rgba, tolerance):
    """Average near-front hull projections; this is a voxel visibility approximation."""
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError('Invalid front-depth tolerance')
    total = np.zeros((len(points), 3), dtype=np.float64)
    counts = np.zeros(len(points), dtype=np.int32)
    fallback_total = np.zeros_like(total)
    fallback_counts = np.zeros_like(counts)
    for (view, k), image in zip(cameras, rgba):
        height, width = image.shape[:2]

        def project(values):
            camera = values @ view[:3, :3].T + view[:3, 3]
            z = camera[:, 2]
            x = np.rint(k[0, 0] * camera[:, 0] / np.maximum(z, 1e-6) + k[0, 2]).astype(int)
            y = np.rint(k[1, 1] * camera[:, 1] / np.maximum(z, 1e-6) + k[1, 2]).astype(int)
            valid = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
            valid &= image[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1), 3] > 127
            return x, y, z, valid

        hx, hy, hz, hvalid = project(hull)
        front = np.full(height * width, np.inf)
        np.minimum.at(front, hy[hvalid] * width + hx[hvalid], hz[hvalid])
        x, y, z, valid = project(points)
        indices = np.flatnonzero(valid)
        colors = image[y[indices], x[indices], :3].astype(np.float64) / 255
        fallback_total[indices] += colors
        fallback_counts[indices] += 1
        qualifying = z[indices] <= front[y[indices] * width + x[indices]] + tolerance
        total[indices[qualifying]] += colors[qualifying]
        counts[indices[qualifying]] += 1
    fallback = counts == 0
    if np.any(fallback_counts == 0):
        raise ValueError('Some initialization points have no valid input projection')
    total[fallback] = fallback_total[fallback]
    counts[fallback] = fallback_counts[fallback]
    return np.clip(total / counts[:, None], .01, .99).astype(np.float32), {
        'points_with_no_near_front_input': int(fallback.sum()),
        'points_using_fallback_all_input_average': int(fallback.sum()),
        'front_depth_tolerance_world_units': float(tolerance),
        'near_front_input_count_histogram': {str(i): int(np.count_nonzero(counts[~fallback] == i)) for i in range(1, len(cameras) + 1)}}
