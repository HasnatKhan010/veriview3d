"""Input-only camera/depth normalization and foreground hull initialization."""

import numpy as np
from PIL import Image


def capture_letterbox(rgb, mask, size=512):
    height, width = rgb.shape[:2]
    if rgb.shape != (height, width, 3) or mask.shape != (height, width):
        raise ValueError("RGB and foreground mask dimensions differ")
    scale = size / max(width, height)
    resized_size = (round(width * scale), round(height * scale))
    image = Image.fromarray(rgb).resize(resized_size, Image.Resampling.LANCZOS)
    foreground = Image.fromarray(mask.astype(np.uint8) * 255).resize(resized_size, Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    alpha = Image.new("L", (size, size), 0)
    offset = ((size - resized_size[0]) // 2, (size - resized_size[1]) // 2)
    canvas.paste(image, offset)
    alpha.paste(foreground, offset)
    return np.asarray(canvas), np.asarray(alpha) > 127


def unproject_capture_depth(depth, views, intrinsics):
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or views.shape != (len(depth), 3, 4) or intrinsics.shape != (len(depth), 3, 3):
        raise ValueError("Camera/depth shapes differ")
    _, height, width = depth.shape
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    points = []
    for index, (view, k) in enumerate(zip(views, intrinsics)):
        z = depth[index]
        camera = np.stack(((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z), axis=-1)
        points.append((camera - view[:3, 3]) @ view[:3, :3])
    return np.stack(points)


def normalized_capture_bounds(points, depth, confidence, masks, views):
    depth = np.asarray(depth).reshape(masks.shape)
    confidence = np.asarray(confidence).reshape(masks.shape)
    valid = masks & (depth > 0) & np.isfinite(depth) & np.isfinite(confidence) & np.isfinite(points).all(axis=-1)
    if np.count_nonzero(valid) < 100:
        raise ValueError("Too few finite foreground depth samples")
    cutoff = float(np.median(confidence[valid]))
    selected = points[valid & (confidence >= cutoff)]
    lower, upper = np.percentile(selected, [1, 99], axis=0)
    span = upper - lower
    if not np.isfinite(span).all() or np.any(span <= 1e-8):
        raise ValueError("Degenerate predicted foreground depth bounds")
    lower, upper = lower - 0.35 * span, upper + 0.35 * span
    center = (lower + upper) / 2
    radius = float(np.linalg.norm(upper - lower) / 2)
    normalized = np.repeat(np.eye(4)[None], len(views), axis=0)
    normalized[:, :3, :3] = views[:, :3, :3]
    normalized[:, :3, 3] = (np.einsum("nij,j->ni", views[:, :3, :3], center) + views[:, :3, 3]) / radius
    return (lower - center) / radius, (upper - center) / radius, normalized, {
        "raw_lower": lower.tolist(), "raw_upper": upper.tolist(), "raw_center": center.tolist(),
        "raw_radius": radius, "depth_confidence_median_cutoff": cutoff,
        "finite_foreground_depth_samples": int(np.count_nonzero(valid)), "retained_depth_samples": len(selected)}


def project_capture_points(points, view, k, size):
    camera = points @ view[:3, :3].T + view[:3, 3]
    z = camera[:, 2]
    safe = np.maximum(z, 1e-6)
    x = np.rint(k[0, 0] * camera[:, 0] / safe + k[0, 2]).astype(np.int32)
    y = np.rint(k[1, 1] * camera[:, 1] / safe + k[1, 2]).astype(np.int32)
    valid = (z > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def initialize_capture_hull(lower, upper, views, intrinsics, masks, rgb, resolution=128, count=20000, seed=42):
    axes = [np.linspace(lo, hi, resolution, dtype=np.float32) for lo, hi in zip(lower, upper)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.ones(len(grid), dtype=bool)
    size = masks.shape[-1]
    for view, k, mask in zip(views, intrinsics, masks):
        for first in range(0, len(grid), 200_000):
            last = min(first + 200_000, len(grid))
            x, y, valid = project_capture_points(grid[first:last], view, k, size)
            inside = np.zeros(last - first, dtype=bool)
            inside[valid] = mask[y[valid], x[valid]]
            occupied[first:last] &= inside
    hull = grid[occupied]
    if len(hull) < count:
        raise ValueError(f"Insufficient silhouette intersection: {len(hull)} hull voxels, need {count}")
    xyz = hull[np.random.default_rng(seed).choice(len(hull), count, replace=False)]
    colors = np.zeros((count, 3), dtype=np.float32)
    color_count = np.zeros((count, 1), dtype=np.float32)
    for view, k, mask, image in zip(views, intrinsics, masks, rgb):
        x, y, valid = project_capture_points(xyz, view, k, size)
        valid &= mask[np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)]
        colors[valid] += image[y[valid], x[valid]].astype(np.float32) / 255
        color_count[valid] += 1
    colors = np.clip(np.where(color_count > 0, colors / np.maximum(color_count, 1), 0.5), 0.01, 0.99)
    return xyz.astype(np.float32), colors.astype(np.float32), len(hull)


def capture_training_inputs(photos, masks, intrinsics_512, resolution=512):
    """Higher-resolution RGB from original pixels; retain the 512 letterbox geometry.

    Camera estimation and initialization remain at their frozen baseline resolution.
    Integer scaling preserves the rounded content bounds and padding, avoiding a
    different aspect transform from independently rounding another letterbox.
    """
    if type(resolution) is not int or resolution not in (512, 1024):
        raise ValueError('Training resolution must be integer 512 or 1024')
    if len(photos) != len(masks) or not photos:
        raise ValueError('Training photos and masks differ')
    intrinsics = np.asarray(intrinsics_512)
    if intrinsics.shape != (len(photos), 3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError('Training intrinsics differ')
    factor = resolution // 512
    rgbs, foregrounds = [], []
    for rgb, mask in zip(photos, masks):
        height, width = rgb.shape[:2]
        if rgb.shape != (height, width, 3) or mask.shape != (height, width):
            raise ValueError('Training RGB and mask dimensions differ')
        base_size = (round(width * 512 / max(width, height)), round(height * 512 / max(width, height)))
        size = tuple(value * factor for value in base_size)
        offset = tuple(((512 - value) // 2) * factor for value in base_size)
        image = Image.new('RGB', (resolution, resolution), (127, 127, 127))
        alpha = Image.new('L', (resolution, resolution), 0)
        image.paste(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS), offset)
        alpha.paste(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST), offset)
        rgbs.append(np.asarray(image)); foregrounds.append(np.asarray(alpha) > 127)
    scaled = intrinsics.copy()
    scaled[:, :2] *= factor
    return np.stack(rgbs), np.stack(foregrounds), scaled
