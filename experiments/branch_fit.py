"""Fit a local 3D deformation to narrow silhouette protrusions, using fixed poses."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def thin_region(mask):
    """Find parts removed by opening, ignoring small contour irregularities."""
    if mask.ndim != 2 or mask.dtype != bool or not mask.any():
        raise ValueError("Expected foreground silhouette")
    radius = int(np.clip(round(np.sqrt(mask.sum()) * 0.15), 6, 28))
    size = 2 * radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    core = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, disk)
    if not core.any():
        return np.zeros_like(mask)
    thin = mask & (distance_transform_edt(core == 0) > radius * 0.35)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype("uint8"))
    keep = stats[:, cv2.CC_STAT_AREA] >= 0.4 * radius**2
    keep[0] = False
    return keep[labels]


def deform(points, inputs, cameras, limit=0.07, steps=55, device="cuda", recall=1.0):
    import torch
    import torch.nn.functional as F
    from joint_geometry import bounded, project, sample, soft_mask

    if not 0 < limit <= 0.15 or steps < 1 or not 1 <= recall <= 6:
        raise ValueError("Invalid motion budget")
    masks = inputs["masks"]
    regions = np.stack([thin_region(m) for m in masks])
    if not regions.any():
        return points.copy(), {"max_motion": 0.0, "thin_pixels": 0}

    def tensor(x):
        return torch.as_tensor(np.array(x, dtype=np.float32), device=device)

    xyz, views, k = map(tensor, [points, cameras, inputs["prior"]])
    uv, z = project(xyz, views, k)
    if not torch.isfinite(uv).all() or (z <= 0.2).any():
        raise ValueError("Invalid initial surface")
    dist = tensor(np.stack([distance_transform_edt(~m) for m in masks]))[:, None]
    region = tensor(np.stack([
        distance_transform_edt(~m) if m.any() else np.full_like(m, 512, dtype=float)
        for m in regions
    ]))[:, None]
    # Smoothly restrict displacements to points near a projected thin feature.
    reach = sample(region, uv)[:, :, 0].amin(0)
    influence = ((22 - reach) / 16).clamp(0, 1)[:, None]
    size = 256
    goal = F.avg_pool2d(tensor(masks)[:, None], 2)
    weight = F.avg_pool2d((1 - region / 18).clamp(0, 1), 2)
    weight = 0.15 + 3.0 * weight
    area = 2.4 * (0.0057 * k[:, None, 0, 0] / z).square()
    grid = (xyz / 0.72).reshape(1, 1, 1, -1, 3)
    lattice = xyz.new_zeros(1, 3, 22, 22, 22, requires_grad=True)
    solver = torch.optim.Adam([lattice], lr=0.07)
    for step in range(steps + 1):
        solver.zero_grad(set_to_none=True)
        flow = bounded(lattice.movedim(1, -1), limit).movedim(-1, 1)
        offset = F.grid_sample(flow, grid, align_corners=True, padding_mode="border")
        offset = offset.reshape(3, -1).T * influence
        uv, z = project(xyz + offset, views, k)
        residual = soft_mask(uv, area, size) - goal
        # Start with broad coverage gradients to reach displaced feet and tips.
        width = 17 if step < steps // 2 else 7
        blurred = F.avg_pool2d(residual, width, 1, width // 2)
        error = residual.square() + 2 * blurred.square()
        # Extra penalty for lost silhouette coverage prevents a spurious
        # reduction in gap error from simply shrinking a thin feature.
        if recall > 1:
            error += (recall - 1) * (
                residual.clamp_max(0).square() + 2 * blurred.clamp_max(0).square()
            )
        loss = ((weight * error).sum((1, 2, 3)) / goal.sum((1, 2, 3))).mean()
        outside = sample(dist, uv)[:, :, 0].clamp_max(20)
        loss = loss + 0.004 * outside.square().mean()
        strain = sum(flow.diff(dim=d).square().mean() for d in (2, 3, 4))
        loss = loss + 14 * strain + 6 * offset.square().mean()
        if step == steps:
            break
        loss.backward()
        solver.step()
        if step == steps * 3 // 4:
            solver.param_groups[0]["lr"] *= 0.25
    if not torch.isfinite(loss) or (z <= 0.1).any():
        raise ValueError("Invalid thin surface")
    stats = {"thin_pixels": int(regions.sum()), "max_motion": float(offset.detach().norm(dim=1).max())}
    return (xyz + offset).detach().cpu().numpy(), stats
