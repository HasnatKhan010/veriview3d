"""Refit appearance with bounded input alignment, keeping geometry fixed."""

import numpy as np
import torch
from surface_trial import SIZE, accumulate, fit, gpu, weights
from texture_flow import align_texture

EDGE_SIGMA = 0.055


def observations(records, maps, images, masks, limit=4.0):
    size = images.shape[1]
    colors = gpu(records["rgba"][:, :3]) / 255
    aligned, shifts = [], []
    for (p, i, w), image, mask in zip(maps, images, masks, strict=True):
        coverage = accumulate(p, w[:, None], size**2)
        rgb = accumulate(p, colors[i] * w[:, None], size**2) / coverage.clamp_min(1e-6)
        result, shift = align_texture(
            rgb.reshape(size, size, 3).cpu().numpy(),
            image.cpu().numpy(),
            mask.cpu().numpy().astype(bool),
            coverage.reshape(size, size).cpu().numpy(),
            limit=limit * size / SIZE,
        )
        aligned.append(result)
        moved = shift > 0.05
        shifts.append(
            {
                "moved": int(moved.sum()),
                "pixels": int(mask.sum().item()),
                "mean_shift": float(shift[moved].mean()) if moved.any() else 0.0,
                "max_shift": float(shift.max()),
            }
        )
    return gpu(np.stack(aligned)), shifts


def recolor(records, maps, images, masks, smoothing=1.0, edge_sigma=None):
    candidate = records.copy()
    fit(candidate, maps, images, masks, smooth=True, smoothing=smoothing, edge_sigma=edge_sigma)
    return candidate


def project_inputs(records, inputs, views, original=None):
    images = gpu(inputs["rgb"] if original is None else original) / 255
    masks = gpu(inputs["masks"])
    size = images.shape[1]
    if original is not None:
        if images.shape != (len(views), 756, 756, 3):
            raise ValueError("Expected matching 756 pixel input photos")
        masks = torch.nn.functional.interpolate(masks[:, None], size=size, mode="nearest-exact")[
            :, 0
        ]
    intrinsics = gpu(inputs["prior"]).clone()
    intrinsics[:, :2] *= size / SIZE
    intrinsics[:, :2, 2] += 0.5 * (size / SIZE - 1.0)
    maps = [weights(records, gpu(v), k, size=size) for v, k in zip(views, intrinsics, strict=True)]
    return images, masks, maps


def selective_fit(records, maps, aligned, masks, selective=True, edge_sigma=None):
    """Use less diffusion on discs that project onto trustworthy image detail."""
    from torch.nn.functional import avg_pool2d

    def pool(values):
        return avg_pool2d(values[:, None], 5, 1, 2)[:, 0]

    luminance = aligned @ aligned.new_tensor([0.299, 0.587, 0.114])
    deviation = (pool(luminance.square()) - pool(luminance).square()).clamp_min(0).sqrt()
    # Disregard mask boundaries and flat regions. Avoid amplifying color bleed.
    texture = ((deviation - 0.025) / 0.07).clamp(0, 1) * (pool(masks) > 0.999)
    prior = gpu(records["rgba"][:, :3]) / 255
    numerator = prior.new_zeros((len(records), 1))
    mass = torch.zeros_like(numerator)
    for (p, i, w), image, mask, detail in zip(maps, aligned, masks, texture, strict=True):
        weight = w[:, None] * mask.reshape(-1, 1)[p]
        observed = image.reshape(-1, 3)[p]
        difference = (prior[i] - observed).abs().mean(1, keepdim=True)
        agree = 1 / (1 + (difference / 0.12).square())
        mass += accumulate(i, weight, len(records))
        numerator += accumulate(i, weight * detail.reshape(-1, 1)[p] * agree, len(records))
    confidence = numerator / (mass + 0.05)
    # Smooth weakly observed regions. Keep the low-support update stable.
    diffusion = (1.12 - 0.94 * confidence) if selective else (1.0 - 0.80 * confidence)
    return recolor(records, maps, aligned, masks, smoothing=diffusion, edge_sigma=edge_sigma)


def refine_texture(records, inputs, views, mode="aligned"):
    if mode not in ("aligned", "guided", "both", "edge"):
        raise ValueError("Unknown texture mode")
    images, masks, maps = project_inputs(records, inputs, views)
    aligned, report = observations(records, maps, images, masks)
    if mode in ("guided", "edge"):
        sigma = EDGE_SIGMA if mode == "edge" else None
        result = selective_fit(records, maps, aligned, masks, selective=False, edge_sigma=sigma)
        return result, report
    return recolor(records, maps, aligned, masks, 0.45 if mode == "both" else 1.0), report
