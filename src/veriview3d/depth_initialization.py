"""Input-only, balanced foreground depth samples and controlled color variants."""
import numpy as np
from PIL import Image

from .capture_initialization import unproject_capture_depth, project_capture_points


class DepthSamplingError(ValueError):
    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.diagnostic = diagnostic


def projected_average_colors(xyz, views, intrinsics, masks, rgb):
    total = np.zeros((len(xyz), 3), dtype=np.float32)
    counts = np.zeros((len(xyz), 1), dtype=np.float32)
    size = masks.shape[-1]
    for view, k, mask, image in zip(views, intrinsics, masks, rgb):
        x, y, valid = project_capture_points(xyz, view, k, size)
        valid &= mask[np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)]
        total[valid] += image[y[valid], x[valid]].astype(np.float32) / 255
        counts[valid] += 1
    colors = np.where(counts > 0, total / np.maximum(counts, 1), .5)
    return np.clip(colors, .01, .99).astype(np.float32)


def sample_foreground_depth(depth, confidence, raw_views, raw_intrinsics, normalized_views, k512,
                            masks, rgb, normalization, count=20000, seed=42,
                            confidence_rule='frozen_pooled_median'):
    """Sample equally per input, using predicted depth/confidence and frozen bounds."""
    n = len(raw_views)
    if n < 2 or count <= 0 or count % n:
        raise ValueError('Depth samples must divide evenly among input photos')
    depth = np.asarray(depth)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    confidence = np.asarray(confidence)
    if confidence.shape != depth.shape or masks.shape[0] != n or rgb.shape != (*masks.shape, 3):
        raise ValueError('Depth, confidence, mask or RGB shapes differ')
    if masks.ndim != 3 or masks.shape[1] != masks.shape[2]:
        raise ValueError('Square input masks required')
    points = unproject_capture_depth(depth, raw_views, raw_intrinsics)
    center = np.asarray(normalization['raw_center'])
    radius = normalization['raw_radius']
    lower, upper = [np.asarray(normalization[key]) for key in ('raw_lower', 'raw_upper')]
    cutoff = normalization['depth_confidence_median_cutoff']
    if (not np.isfinite(radius) or radius <= 0 or not np.isfinite(cutoff) or
            any(x.shape != (3,) or not np.isfinite(x).all() for x in (center, lower, upper)) or np.any(lower >= upper)):
        raise ValueError('Invalid frozen depth normalization')
    generator = np.random.default_rng(seed)
    selected_points, selected_colors, rows, candidate_sets = [], [], [], []
    per_input = count // n
    if confidence_rule not in ('frozen_pooled_median', 'per_input_foreground_median'):
        raise ValueError('Unknown declared confidence rule')
    for index in range(n):
        h, w = depth.shape[1:]
        foreground = np.asarray(Image.fromarray(masks[index].astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) > 0
        finite = foreground & (depth[index] > 0) & np.isfinite(depth[index]) & np.isfinite(confidence[index]) & np.isfinite(points[index]).all(axis=-1)
        local_cutoff = (float(np.median(confidence[index][finite])) if finite.any() else cutoff) if confidence_rule == 'per_input_foreground_median' else cutoff
        valid = (finite & (confidence[index] >= local_cutoff) &
                 (points[index] >= lower).all(axis=-1) & (points[index] <= upper).all(axis=-1))
        candidates = ((points[index][valid] - center) / radius).astype(np.float32)
        x, y, projected = project_capture_points(candidates, normalized_views[index], k512[index], masks.shape[-1])
        projected &= masks[index][np.clip(y, 0, masks.shape[-1] - 1), np.clip(x, 0, masks.shape[-1] - 1)]
        candidates, x, y = candidates[projected], x[projected], y[projected]
        candidate_sets.append((candidates, x, y))
        rows.append({'input_index': index + 1, 'finite_foreground_points': int(finite.sum()),
                     'foreground_confidence_median': float(np.median(confidence[index][finite])) if finite.any() else None,
                     'effective_confidence_cutoff': local_cutoff, 'eligible_points': len(candidates), 'requested_points': per_input})
    if any(row['eligible_points'] < per_input for row in rows):
        short = ', '.join(f"{row['input_index']}: {row['eligible_points']}" for row in rows if row['eligible_points'] < per_input)
        raise DepthSamplingError(f'Insufficient eligible depth samples (input: count): {short}; need {per_input} per input',
                                 {'confidence_rule': confidence_rule, 'frozen_pooled_cutoff': cutoff, 'rows': rows})
    for index, (candidates, x, y) in enumerate(candidate_sets):
        chosen = generator.choice(len(candidates), per_input, replace=False)
        selected_points.append(candidates[chosen])
        selected_colors.append(rgb[index][y[chosen], x[chosen]].astype(np.float32) / 255)
        rows[index]['selected_points'] = per_input
    xyz = np.concatenate(selected_points).astype(np.float32)
    source = np.clip(np.concatenate(selected_colors), .01, .99).astype(np.float32)
    average = projected_average_colors(xyz, normalized_views, k512, masks, rgb)
    return xyz, average, source, {'sampling': 'seeded without replacement within each input, equal counts per input; cross-input geometric overlap allowed',
                                 'rows': rows, 'point_count': len(xyz), 'frozen_pooled_cutoff': cutoff, 'confidence_rule': confidence_rule,
                                 'source_colors': 'nearest RGB pixel in the depth point source photo, within its predicted foreground; not proof of exact surface or unseen texture'}
