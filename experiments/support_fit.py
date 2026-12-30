"""Optimize support position and tilt without letting an individual foot collapse."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def fit_supports(body, patches, inputs, cameras, anchor, parts, budget=0.15, steps=80):
    from joint_geometry import bounded, project, sample, soft_mask

    def tensor(a):
        return torch.as_tensor(np.array(a, np.float32), device="cuda")

    masks = inputs["masks"]
    views, k = tensor(cameras), tensor(inputs["prior"])
    outside = tensor([distance_transform_edt(~m) for m in masks])[:, None]
    goal = F.avg_pool2d(tensor(masks)[:, None], 2)
    base = tensor(body["xyz"])
    xyz = tensor(np.concatenate([p["xyz"] for p in patches]))
    group = torch.repeat_interleave(
        torch.arange(len(patches), device="cuda"),
        torch.tensor([len(p) for p in patches], device="cuda"),
    )
    uv, z = project(torch.cat((base, xyz)), views, k)
    y = uv[anchor, len(base):, 1]
    top = tensor([p[0, 0] for p in parts])[group]
    bottom = tensor([p[-1, 0] for p in parts])[group]
    alpha = ((y - top) / (bottom - top).clamp_min(1)).clamp(0, 1)[:, None]
    area = 2.4 * (0.0057 * k[:, None, 0, 0] / z).square()
    # Factor out the fixed torso's transmittance.
    trans = 1 - soft_mask(uv[:, :len(base)], area[:, :len(base)], 256)
    area = area[:, len(base):]
    params = xyz.new_zeros(len(patches), 2, 3, requires_grad=True)
    solver = torch.optim.Adam([params], lr=0.045)
    for step in range(steps + 1):
        solver.zero_grad(set_to_none=True)
        shift = bounded(params, budget)
        offsets = torch.lerp(shift[group, 0], shift[group, 1], alpha)
        uv, z = project(xyz + offsets, views, k)
        residual = 1 - trans * (1 - soft_mask(uv, area, 256)) - goal
        width = 13 if step < steps // 2 else 5
        blurred = F.avg_pool2d(residual, width, 1, width // 2)
        image = (residual.square() + 2 * blurred.square()).sum((1, 2, 3))
        loss = (image / goal.sum((1, 2, 3))).mean()
        spill = sample(outside, uv)[:, :, 0]
        loss = loss + 0.002 * spill.square().mean() + shift.square().mean()
        if step == steps:
            break
        loss.backward()
        solver.step()
        if step == steps * 3 // 4:
            solver.param_groups[0]["lr"] *= 0.25
    if not torch.isfinite(loss) or (z <= 0.1).any():
        raise ValueError("Invalid support fit")
    return shift.detach().cpu().numpy()
