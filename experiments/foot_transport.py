"""Move existing samples toward separated silhouette supports without deleting any."""

import numpy as np
from support_lift import profiles, project, unproject


def match(source, target, device, blur=3.0):
    """Barycentric Sinkhorn map, with uniform target mass per foreground pixel."""
    import torch

    a, b = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (source, target)]
    cost = torch.cdist(a, b).square()
    cost -= cost.amin(1, keepdim=True)
    kernel = (-cost / (2 * blur**2)).clamp_min(-75).exp()
    v = torch.ones_like(b[:, 0])
    for _ in range(90):
        u = 1 / (kernel @ v).clamp_min(1e-30)
        v = (len(a) / len(b)) / (kernel.T @ u).clamp_min(1e-30)
    return ((kernel @ (v[:, None] * b)) / (kernel @ v)[:, None].clamp_min(1e-30)).cpu().numpy()


def propose(points, inputs, views, depth_weight=0.0, device="cuda"):
    parts = [profiles(mask) for mask in inputs["masks"]]
    anchor = max(range(len(parts)), key=lambda i: len(parts[i]))
    feet = parts[anchor]
    if len(feet) < 3:
        return None
    view, k = views[anchor], inputs["prior"][anchor]
    uv, z = project(points, view, k)
    left = min((p[:, 1] - p[:, 2]).min() for p in feet) - 8
    right = max((p[:, 1] + p[:, 2]).max() for p in feet) + 8
    bottom = max(p[-1, 0] for p in feet)
    height = np.median([len(p) for p in feet])
    start = bottom - height - 6

    def lower(xy):
        x, y = xy.T
        return (x > left) & (x < right) & (y >= start)

    xy = np.argwhere(inputs["masks"][anchor])[:, ::-1]
    goal = xy[lower(xy)]
    ids = np.where(lower(uv))[0]
    if not len(ids) or not len(goal) or len(ids) > 0.35 * len(points):
        return None
    # Uniform image bins keep dense surface patches from monopolizing the transport.
    # Retain depth layers when requested, so a merged footprint can move apart.
    src = uv[ids].copy()
    if depth_weight:
        x = src[:, 0]
        depth = z[ids]
        residual = depth - np.polyval(np.polyfit(x, depth, 1), x)
        src[:, 0] += depth_weight * residual * k[0, 0] / depth
    bins, inverse = np.unique(np.rint(src / 2), axis=0, return_inverse=True)
    if len(goal) > 6000:
        goal = goal[:: int(np.ceil(len(goal) / 6000))]
    if len(bins) > 5000:
        return None
    warp = match(bins * 2, goal, device)
    mapped = warp[inverse.reshape(-1)] + src - np.rint(src / 2) * 2
    proposed = unproject(mapped, z[ids], view, k)
    delta = proposed - points[ids]
    fade = np.clip((uv[ids, 1] - start) / 12, 0, 1)
    offsets = np.zeros_like(points)
    offsets[ids] = fade[:, None] * delta
    return offsets, anchor


def transport(points, inputs, views, strength=0.5, depth_weight=0.0, device="cuda"):
    proposal = propose(points, inputs, views, depth_weight, device)
    if proposal is None:
        return points.copy(), {"moved": 0}
    offsets, anchor = proposal
    motion = np.linalg.norm(offsets, axis=1)
    offsets *= np.minimum(strength, 0.15 / motion.clip(1e-6))[:, None]
    return points + offsets, {
        "moved": int((motion > 0).sum()),
        "anchor": anchor,
        "max_motion": float(np.linalg.norm(offsets, axis=1).max()),
    }
