"""Transfer supported, high-frequency luminance residuals to visible surface samples."""

import numpy as np
import torch
import torch.nn.functional as F


def band(image, size):
    return image - F.avg_pool2d(image, size, stride=1, padding=size // 2)


def restore(colors, maps, images, masks, steps=12, strength=1.0, dominant=True):
    """Keep chroma and 3D support fixed. Solve only for a bounded luma correction."""
    if steps < 1 or not 0 < strength <= 2 or len(maps) != len(images):
        raise ValueError("Invalid detail fit")
    n, h, w = masks.shape
    if images.shape != (n, h, w, 3) or colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("Invalid appearance inputs")
    luma = colors.new_tensor([0.299, 0.587, 0.114])
    base = colors @ luma
    target = (images @ luma).reshape(n, 1, h, w)
    pixel, sample, weight = [
        torch.cat(parts) for parts in zip(*[
            (p + v * h * w, i, a) for v, (p, i, a) in enumerate(maps)
        ])
    ]

    def collect(index, values, count):
        return values.new_zeros(count).index_add_(0, index, values)

    coverage = collect(pixel, weight, n * h * w)
    safe = (coverage > 0.97).reshape(n, 1, h, w) & masks[:, None].bool()
    interior = F.avg_pool2d(safe.float(), 9, 1, 4) > 0.999
    a = weight / coverage[pixel].clamp_min(1e-6)

    def render(values):
        return collect(pixel, a * values[sample], n * h * w).reshape(n, 1, h, w)

    residual = target - render(base)
    # Strongly disagreeing low-frequency colors suggest an occlusion or geometry error.
    consistency = 1 / (1 + (F.avg_pool2d(residual, 7, 1, 3) / 0.10).square())
    trust = (interior * consistency).flatten()
    valid = a * trust[pixel]
    if dominant:
        # Favor the view with the most visible projected area on this sample.
        ids = (pixel // (w * h)) * len(base) + sample
        mass = collect(ids, valid, n * len(base)).reshape(n, -1)
        relative = mass / mass.amax(0).clamp_min(1e-5)
        valid = valid * relative.flatten()[ids].square()
    norm = collect(sample, valid, len(base))
    delta = torch.zeros_like(base)
    for step in range(steps):
        error = residual - render(delta)
        detail = band(error, 7 if step < steps // 2 else 3)
        grad = collect(sample, valid * detail.flatten()[pixel], len(base))
        delta = (0.96 * delta + 0.55 * grad / (norm + 0.03)).clamp(-0.18, 0.18)
    return (colors + strength * delta[:, None]).clamp(0, 1)


def restore_texture(records, inputs, views, *, aligned=True, native=False, **settings):
    from texture_fit import observations, project_inputs

    images, masks, maps = project_inputs(records, inputs, views, inputs["original"] if native else None)
    if aligned:
        images, _ = observations(records, maps, images, masks)
    colors = torch.as_tensor(np.copy(records["rgba"][:, :3]), device=images.device) / 255
    updated = restore(colors, maps, images, masks, **settings)
    output = records.copy()
    output["rgba"][:, :3] = (updated * 255).round().byte().cpu().numpy()
    return output
