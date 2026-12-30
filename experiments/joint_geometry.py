"""Input-only joint registration of a camera rig and a smooth 3D displacement field."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def bounded(vector, radius):
    return radius * vector / (1 + vector.square().sum(-1, keepdim=True)).sqrt()


def transformed_views(
    views, parameters, rotation_limit=0.055, pivot=0.0, translation_limit=0.028
):
    # Zero-mean increments discourage global drift in the original world frame.
    delta = parameters - parameters.mean(0)
    rotation = bounded(delta[:, :3], rotation_limit)
    translation = bounded(delta[:, 3:], translation_limit)
    x, y, z = rotation.unbind(1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(-1, 3, 3)
    r0 = views[:, :, :3]
    rot = r0 @ torch.matrix_exp(skew)
    if pivot:
        # Move the pivot along the line from object origin to optical center.
        # At 1, turns preserve the center and only axial translation is allowed.
        axis = r0[:, 2, :]
        axial = (translation * axis).sum(1, keepdim=True) * axis
        origin = r0.transpose(1, 2) @ views[:, :, 3:]
        anchored = rot @ (origin + axial[:, :, None])
        free = views[:, :, 3:] + r0 @ translation[:, :, None]
        t = (1 - pivot) * free + pivot * anchored
        translation = (1 - pivot) * translation + pivot * axial
    else:
        t = views[:, :, 3:] + r0 @ translation[:, :, None]
    return torch.cat([rot, t], 2), rotation, translation


def project(xyz, views, k):
    cam = xyz @ views[:, :, :3].transpose(1, 2) + views[:, None, :, 3]
    depth = cam[:, :, 2]
    uv = (cam @ k.transpose(1, 2))[:, :, :2] / depth.clamp_min(0.01)[:, :, None]
    return uv, depth


def soft_mask(uv, area, side):
    """Rasterize a bilinear density proxy. Visibility is not needed for silhouettes."""
    xy = ((uv + 0.5) * (side / 512) - 0.5).clamp(0, side - 1.001)
    base = xy.floor()
    u, v = (xy - base).unbind(-1)
    density = area * (side / 512) ** 2
    index = (base[:, :, 1] * side + base[:, :, 0]).long()
    result = uv.new_zeros(len(uv), side * side)
    for offset, weight in [
        (0, (1 - u) * (1 - v)),
        (1, u * (1 - v)),
        (side, (1 - u) * v),
        (side + 1, u * v),
    ]:
        result.scatter_add_(1, index + offset, density * weight)
    return 1.0 - torch.exp(-result.reshape(-1, 1, side, side))


def sample(field, uv):
    coords = (uv * (2 / 511) - 1).unsqueeze(1)
    return (
        F.grid_sample(field, coords, padding_mode="border", align_corners=True)
        .squeeze(2)
        .transpose(1, 2)
    )


def visibility(uv, z, masks):
    x, y = uv.round().long().clamp(0, 511).unbind(-1)
    ids = y * 512 + x
    depth = z.new_full((len(z), 512**2), float("inf"))
    depth.scatter_reduce_(1, ids, z, reduce="amin")
    front = z <= depth.gather(1, ids) + 0.009
    interior = F.avg_pool2d(masks, 7, 1, 3)
    return front & (sample(interior, uv)[:, :, 0] > 0.999)


def optimize(
    points,
    cameras,
    intrinsics,
    images,
    masks,
    *,
    mode="joint",
    steps=64,
    width=10,
    limit=0.04,
    photo=0.0,
    pose_scale=1.0,
    rotation_limit=0.055,
    pivot=0.0,
    translation_limit=0.028,
    warmup=0,
    device="cuda",
):
    """Optimize pose and shape in the input coordinate frame, with fixed intrinsics."""
    if (
        mode not in ("camera", "shape", "joint")
        or steps < 1
        or not 0 < limit <= 0.07
        or not 4 <= width <= 20
    ):
        raise ValueError("Invalid registration settings")
    if not 0 < pose_scale <= 1 or not 0 <= photo <= 2:
        raise ValueError("Invalid pose or color weight")
    if not 0 <= translation_limit <= 0.028:
        raise ValueError("Invalid translation limit")
    if not 0 <= pivot <= 1:
        raise ValueError("Invalid camera pivot")
    if not 0 <= rotation_limit <= 0.055:
        raise ValueError("Invalid rotation limit in radians")
    if not 0 <= warmup < steps or (warmup and mode != "joint"):
        raise ValueError("Invalid camera warmup")
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing or invalid 3D points")
    n = len(cameras)
    if n not in (4, 5) or np.shape(cameras) != (n, 3, 4) or np.shape(intrinsics) != (n, 3, 3):
        raise ValueError("Expected four or five input cameras")
    if (
        not np.isfinite(cameras).all()
        or not np.isfinite(intrinsics).all()
        or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)
    ):
        raise ValueError("Invalid camera calibration")
    if images.dtype != np.uint8:
        raise ValueError("Expected 8-bit input photos")
    if masks.shape != (n, 512, 512) or masks.dtype != bool or images.shape != (n, 512, 512, 3):
        raise ValueError("Expected aligned photos and masks")
    if not masks.any((1, 2)).all() or masks.all((1, 2)).any():
        raise ValueError("Missing foreground or background")

    def tensor(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)

    xyz, initial, k = map(tensor, (points, cameras, intrinsics))
    target = tensor(masks)[:, None]
    rgb = tensor(images).permute(0, 3, 1, 2) / 255
    distances = tensor(np.stack([distance_transform_edt(~m) for m in masks]))[:, None]
    uv0, z0 = project(xyz, initial, k)
    if not torch.isfinite(uv0).all() or (z0 <= 0.1).any():
        raise ValueError("Invalid initial projection")
    # Weight each sample by its approximate projected area for the 224-cell fit.
    area = 2.4 * (0.0057 * k[:, None, 0, 0] / z0).square()
    visible = visibility(uv0, z0, target) if photo else None
    grid = (xyz / 0.72).reshape(1, 1, 1, -1, 3)
    pose = xyz.new_zeros(n, 6, requires_grad=mode != "shape")
    field = xyz.new_zeros(1, 3, width, width, width, requires_grad=mode != "camera")
    solver = torch.optim.Adam([{"params": [pose], "lr": 0.042}, {"params": [field], "lr": 0.06}])
    side = 256
    goal = F.avg_pool2d(target, 2)
    size = goal.sum((1, 2, 3))
    stats = []
    for step in range(steps + 1):
        solver.zero_grad(set_to_none=True)
        views, angles, translations = transformed_views(
            initial, pose * pose_scale, rotation_limit, pivot, translation_limit
        )
        lattice = field.detach() if step < warmup else field
        flow = bounded(lattice.movedim(1, -1), limit).movedim(-1, 1)
        offset = (
            F.grid_sample(flow, grid, align_corners=True, padding_mode="border").reshape(3, -1).T
        )
        uv, z = project(xyz + offset, views, k)
        silhouette = soft_mask(uv, area, side)
        residual = silhouette - goal
        blur = F.avg_pool2d(residual, 7, 1, 3)
        outline = ((residual.square() + blur.square()).sum((1, 2, 3)) / size).mean()
        outside = sample(distances, uv)[:, :, 0].clamp(max=25)
        spill = outside.square().mean()
        strain = sum(flow.diff(dim=d).square().mean() for d in (2, 3, 4))
        prior = 22 * strain + 16 * offset.square().mean() + 0.002 * pose.square().mean()
        loss = outline + 0.006 * spill + prior
        if photo:
            scale = 7 if step < steps // 2 else 3
            values = sample(F.avg_pool2d(rgb, scale, 1, scale // 2), uv)
            valid = visible & (sample(target, uv)[:, :, 0] > 0.99)
            count = valid.sum(0)
            mean = (values * valid[:, :, None]).sum(0) / count.clamp_min(1)[:, None]
            error = ((values - mean).square().mean(-1) + 0.0004).sqrt() - 0.02
            overlap = valid & (count >= 2)
            loss = loss + photo * (error * overlap).sum() / overlap.sum().clamp_min(1)
        if step in (0, steps):
            stats.append(
                {
                    "outline": float(outline.detach()),
                    "spill": float(spill.detach()),
                    "loss": float(loss.detach()),
                }
            )
        if step == steps:
            break
        loss.backward()
        solver.step()
        if step == steps * 3 // 4:
            for group in solver.param_groups:
                group["lr"] *= 0.25
    if not torch.isfinite(loss) or (z <= 0.1).any():
        raise ValueError("Invalid optimized geometry")
    def camera_centers(rig):
        return -(rig[:, :, :3].transpose(1, 2) @ rig[:, :, 3:]).squeeze(-1)

    shift = camera_centers(views.detach()) - camera_centers(initial)
    info = {
        "center_shift": shift.norm(dim=1).tolist(),
        "trace": stats,
        "mean_motion": float(offset.detach().norm(dim=1).mean()),
        "max_motion": float(offset.detach().norm(dim=1).max()),
        "rotation_deg": torch.rad2deg(angles.detach().norm(dim=1)).tolist(),
        "translation": translations.detach().norm(dim=1).tolist(),
    }
    return (xyz + offset).detach().cpu().numpy(), views.detach().cpu().numpy(), info
