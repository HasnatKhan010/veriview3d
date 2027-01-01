"""Transfer supported, high-frequency luminance residuals to visible surface samples."""

import numpy as np
import torch
import torch.nn.functional as F


def band(image, size):
    return image - F.avg_pool2d(image, size, stride=1, padding=size // 2)


def restore(
    colors,
    maps,
    images,
    masks,
    steps=12,
    strength=1.0,
    dominant=True,
    coherent=0.0,
    power=2.0,
    threshold=0.0,
    dark=1.0,
    oriented=0.0,
    ridge=0.0,
    margin=4,
):
    """Fit brightness on visible samples. The optional ridge pass favors dark strokes."""
    if steps < 1 or not 0 < strength <= 2 or len(maps) != len(images):
        raise ValueError("Invalid detail fit")
    if not 0 <= ridge <= 4 or margin not in (3, 4):
        raise ValueError("Invalid ridge strength or coverage margin")
    n, h, w = masks.shape
    if images.shape != (n, h, w, 3) or colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("Invalid appearance inputs")
    luma = colors.new_tensor([0.299, 0.587, 0.114])
    base = colors @ luma
    target = (images @ luma).reshape(n, 1, h, w)
    pixel, sample, weight = [
        torch.cat(parts)
        for parts in zip(*[(p + v * h * w, i, a) for v, (p, i, a) in enumerate(maps)])
    ]

    def collect(index, values, count):
        return values.new_zeros(count).index_add_(0, index, values)

    coverage = collect(pixel, weight, n * h * w)
    safe = (coverage > 0.97).reshape(n, 1, h, w) & masks[:, None].bool()
    interior = F.avg_pool2d(safe.float(), 2 * margin + 1, 1, margin) > 0.999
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
        valid = valid * relative.flatten()[ids].pow(power)
    if coherent:
        # Favor existing, supported contours over new high-contrast noise.
        def pool(t):
            return F.avg_pool2d(t, 5, 1, 2)

        observed = band(target, 5)
        predicted = band(render(base), 5)
        correlation = (
            pool(observed * predicted)
            / (pool(observed.square()) * pool(predicted.square()) + 1e-7).sqrt()
        )
        confidence = (correlation / coherent).clamp(0, 1)
        valid *= confidence.flatten()[pixel]
        residual = residual * confidence
    if threshold:
        # Use the observed local dynamic range to limit noise in flat regions.
        contrast = F.avg_pool2d(band(target, 5).square(), 5, 1, 2).sqrt()
        gate = ((contrast - threshold / 2) / threshold).clamp(0, 1)
        residual = residual * gate
    if oriented:
        # Eigenvalue contrast of the image structure tensor separates lines from noise.
        def window(x):
            return F.avg_pool2d(x, 5, 1, 2)

        dy, dx = torch.gradient(target, dim=(-2, -1))
        xx, yy, xy = window(dx.square()), window(dy.square()), window(dx * dy)
        anisotropy = ((xx - yy).square() + 4 * xy.square()).sqrt() / (xx + yy + 0.0005)
        focus = (anisotropy / oriented).clamp(0, 1)
    if ridge:
        # Signed local ridge strength. Preserve flat areas and avoid bright halos.
        ridge_map = (-band(target, 7) / 0.12).clamp(0, 1)
        ridge_map = F.avg_pool2d(ridge_map, 3, 1, 1)
    norm = collect(sample, valid, len(base))
    delta = torch.zeros_like(base)
    for step in range(steps):
        error = residual - render(delta)
        detail = band(error, 7 if step < steps // 2 else 3)
        if oriented:
            detail = detail * focus
        if ridge:
            detail *= 1 + ridge * (ridge_map - 0.2)
        if dark != 1:
            detail = detail.minimum(detail * dark)
        grad = collect(sample, valid * detail.flatten()[pixel], len(base))
        delta = (0.96 * delta + 0.55 * grad / (norm + 0.03)).clamp(-0.18, 0.18)
    return (colors + strength * delta[:, None]).clamp(0, 1)


def restore_texture(records, inputs, views, *, aligned=True, native=False, **settings):
    from texture_fit import observations, project_inputs

    images, masks, maps = project_inputs(
        records, inputs, views, inputs["original"] if native else None
    )
    if aligned:
        images, _ = observations(records, maps, images, masks)
    colors = torch.as_tensor(np.copy(records["rgba"][:, :3]), device=images.device) / 255
    updated = restore(colors, maps, images, masks, **settings)
    output = records.copy()
    output["rgba"][:, :3] = (updated * 255).round().byte().cpu().numpy()
    return output
