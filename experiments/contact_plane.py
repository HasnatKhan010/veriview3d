"""Redistribute paired support samples laterally in an estimated ground plane."""

import numpy as np
from support_lift import profiles, project


def spread(points, inputs, views, width=0.05, lift=0.10, drop=0.0):
    candidates = [profiles(mask) for mask in inputs["masks"]]
    unchanged = {"paired": False}
    if max(map(len, candidates)) != 4:
        return points.copy(), unchanged
    anchor = next(i for i, items in enumerate(candidates) if len(items) == 4)
    feet = candidates[anchor]
    view, k = views[anchor], inputs["prior"][anchor]
    uv, depth = project(points, view, k)
    height = np.median([len(r) for r in feet])
    cutoff = max(r[-1, 0] for r in feet) - 0.75 * height
    left, right = feet[0][:, 1].mean(), feet[-1][:, 1].mean()
    low = (uv[:, 1] >= cutoff) & (uv[:, 0] >= left - height) & (uv[:, 0] <= right + height)
    if low.sum() < 100 or low.mean() > 0.25:
        return points.copy(), unchanged
    origin = points[low].mean(0)
    values, axes = np.linalg.eigh(np.cov(points[low].T))
    if values[1] <= 3 * values[0] or values[2] <= 3 * values[1]:
        return points.copy(), unchanged
    normal, transverse, along = axes.T
    if normal @ view[1, :3] < 0:
        normal = -normal
    foot = (points - origin) @ normal
    longitudinal = (points - origin) @ along
    lateral = (points - origin) @ transverse
    wall = np.percentile(foot[low], 97)
    scale = height * np.median(depth[low]) / k[0, 0]
    floor = np.clip(1 - (wall - foot) / (1.25 * scale), 0, 1)
    floor = floor**2 * (3 - 2 * floor)
    delta = np.zeros_like(points)
    for side in (-1, 1):
        support = low & (longitudinal * side > 0)
        if support.sum() < 50:
            return points.copy(), unchanged
        center = np.median(longitudinal[support])
        mid = np.median(lateral[support])
        radius = np.percentile(np.abs(lateral[support] - mid), 90)
        if radius < 0.02:
            return points.copy(), unchanged
        reach = np.clip(2 - np.abs(longitudinal - center) / (scale * 0.8), 0, 1)
        relative = (lateral - mid) / radius
        s = np.tanh(3 * relative)
        curl = drop - lift * (1 - s**2)
        delta += (floor * reach)[:, None] * (
            width * s[:, None] * transverse + curl[:, None] * normal
        )
    return points + delta, {
        "paired": True,
        "max_spread": float(np.linalg.norm(delta, axis=1).max()),
    }
