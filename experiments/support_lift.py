"""Experimental round cross-sections for separated supports of upright objects."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree


def profiles(mask):
    from branch_fit import thin_region

    thin = thin_region(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype("uint8"))
    ys, xs = np.where(mask)
    floor = ys.min() + 0.78 * np.ptp(ys)
    parts = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if y + h < floor or h < 9 or h < 0.65 * w or area < 0.003 * mask.sum():
            continue
        rows = []
        for v in range(y, y + h):
            u = np.where(labels[v] == i)[0]
            if len(u) >= 3:
                rows.append((v, (u[0] + u[-1]) * 0.5, (u[-1] - u[0] + 1) * 0.5))
        if len(rows) >= 8:
            parts.append(np.asarray(rows))
    return sorted(parts, key=lambda r: r[:, 1].mean())


def unproject(uv, depth, view, k):
    rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(k).T
    return (rays * np.asarray(depth)[:, None] - view[:, 3]) @ view[:, :3]


def project(points, view, k):
    camera = points @ view[:, :3].T + view[:, 3]
    z = camera[:, 2]
    return (camera @ k.T)[:, :2] / z[:, None].clip(0.01), z


def find_depth(rows, anchor, views, ks, fields, tree, depths):
    """Prefer broad silhouette support in other views near the initial surface."""
    sub = rows[len(rows) // 2::2]
    uv = np.tile(sub[:, [1, 0]], (len(depths), 1))
    z = np.repeat(depths, len(sub))
    points = unproject(uv, z, views[anchor], ks[anchor])
    radius = np.tile(sub[:, 2], len(depths)) * z / ks[anchor, 0, 0]
    distance = tree.query(points)[0]
    cost = 0.4 * distance * ks[anchor, 0, 0] / z
    for i, (view, k, field) in enumerate(zip(views, ks, fields, strict=True)):
        if i == anchor:
            continue
        uv, d = project(points, view, k)
        clearance = map_coordinates(field, uv.T[::-1], order=1, cval=-512)
        expected = 0.65 * radius * k[0, 0] / d.clip(0.01)
        cost += np.where(d > 0, np.maximum(0, expected - clearance), 512)
    mean = cost.reshape(len(depths), -1).mean(1)
    index = int(mean.argmin())
    return float(depths[index]), float(mean[index])


def rings(rows, depth, view, k, width, spacing=0.7, extension=6):
    """Sample a smooth stack of elliptical cross-sections and cap the foot."""
    y, x, r = rows.T
    sample_y = np.arange(y[0] - extension, y[-1] + 0.5, spacing)
    centers = np.interp(sample_y, y, gaussian_filter1d(x, 1.2))
    radii = np.interp(sample_y, y, gaussian_filter1d(r, 1.0))
    rings = []
    for cy, cx, radius in zip(sample_y, centers, radii, strict=True):
        angles = np.arange(0, 2 * np.pi, spacing / radius)
        u = cx + radius * np.cos(angles)
        z = depth * (1 + width * radius * np.sin(angles) / k[0, 0])
        rings.append(np.column_stack((u, np.full_like(u, cy), z)))
    for radius in np.arange(0.1, radii[-1], spacing):
        angles = np.arange(0, 2 * np.pi, spacing / radius)
        u = centers[-1] + radius * np.cos(angles)
        z = depth * (1 + width * radius * np.sin(angles) / k[0, 0])
        rings.append(np.column_stack((u, np.full_like(u, sample_y[-1]), z)))
    coords = np.vstack(rings)
    return unproject(coords[:, :2], coords[:, 2], view, k)


def rectangular_offsets(feet, length_scale):
    """Project four ordered foot centers to a level, rectangular stance."""
    left, right = feet[:2].mean(0), feet[2:].mean(0)
    along = (right - left) * 0.5
    across = (feet[1] - feet[0] + feet[3] - feet[2]) * 0.25
    normal = np.cross(along, across)
    if min(np.linalg.norm(along), np.linalg.norm(across)) < 0.035 or np.linalg.norm(normal) < 0.003:
        raise ValueError("Degenerate stance")
    normal /= np.linalg.norm(normal)
    side = np.cross(normal, along)
    side *= np.linalg.norm(across) / np.linalg.norm(side)
    offsets = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) @ np.stack([along * length_scale, side])
    return feet.mean(0) + offsets - feet


def lift(records, inputs, views, width=0.85, cut=0.0, attach=False, budget=0.0, stance=None):
    if not 0.4 <= width <= 1.2 or not -6 <= cut <= 6:
        raise ValueError("Invalid support dimensions")
    masks, ks = inputs["masks"], inputs["prior"]
    candidates = [profiles(m) for m in masks]
    anchor = max(range(len(masks)), key=lambda i: len(candidates[i]))
    parts = candidates[anchor]
    if len(parts) < 3:
        return records.copy(), {"supports": 0}
    view, k = views[anchor], ks[anchor]
    uv, z = project(records["xyz"], view, k)
    depths = np.linspace(z.min(), z.max(), 160)
    tree = cKDTree(records["xyz"])
    fields = [distance_transform_edt(m) - distance_transform_edt(~m) for m in masks]
    solved = [find_depth(p, anchor, views, ks, fields, tree, depths) for p in parts]
    if any(cost > 14 for _, cost in solved):
        return records.copy(), {"supports": 0}
    # Keep the body and overlap the attachments. Limit replacement to the foot band.
    centers = [p[:, 1].mean() for p in parts]
    tops = [p[0, 0] for p in parts]
    band = np.interp(uv[:, 0], centers, tops) + cut
    left = min((p[:, 1] - p[:, 2]).min() for p in parts)
    right = max((p[:, 1] + p[:, 2]).max() for p in parts)
    remove = (uv[:, 1] >= band) & (uv[:, 0] >= left - 4) & (uv[:, 0] <= right + 4)
    body = records[~remove]
    if len(body) < 0.6 * len(records):
        return records.copy(), {"supports": 0}
    added = []
    for profile, (depth, _) in zip(parts, solved, strict=True):
        xyz = rings(profile, depth, view, k, width)
        patch = np.zeros(len(xyz), dtype=records.dtype)
        patch["xyz"] = xyz
        patch["scale"] = 0.49 * depth / k[0, 0]
        patch["q"] = (255, 128, 128, 128)
        patch["rgba"][:, 3] = 235
        xy = project(xyz, view, k)[0].round().astype(int).clip(0, 511)
        patch["rgba"][:, :3] = inputs["rgb"][anchor, xy[:, 1], xy[:, 0]]
        added.append(patch)
    contacts = []
    if attach:
        shifts = np.zeros((len(parts), 2, 3))
        if budget:
            from support_fit import fit_supports

            shifts = fit_supports(body, added, inputs, views, anchor, parts, budget=budget)
        if stance is not None:
            if len(parts) != 4:
                return records.copy(), {"supports": 0}
            xy = np.array([[p[-3:, 1].mean(), p[-1, 0]] for p in parts])
            feet = unproject(xy, np.array(solved)[:, 0], view, k)
            try:
                correction = rectangular_offsets(feet, stance)
            except ValueError:
                return records.copy(), {"supports": 0}
            shifts[:, 1] = correction
            shifts[:, 0] += 0.35 * correction
        tree = cKDTree(body["xyz"])
        for index, (profile, (depth, _)) in enumerate(zip(parts, solved, strict=True)):
            for extension in range(6, 31, 4):
                xyz = rings(profile, depth, view, k, width, extension=extension)
                uv = project(xyz, view, k)[0]
                alpha = np.interp(uv[:, 1], profile[[0, -1], 0], [0.0, 1.0])
                xyz += shifts[index, 0] + alpha[:, None] * (shifts[index, 1] - shifts[index, 0])
                contact = int((tree.query(xyz[uv[:, 1] < profile[0, 0]])[0] < 0.01).sum())
                if contact >= 24:
                    break
            if contact < 24:
                return records.copy(), {"supports": 0, "rejected": "disconnected"}
            contacts.append(contact)
            patch = np.resize(added[index], len(xyz))
            patch["xyz"] = xyz
            xy = project(xyz, view, k)[0].round().astype(int).clip(0, 511)
            patch["rgba"][:, :3] = inputs["rgb"][anchor, xy[:, 1], xy[:, 0]]
            added[index] = patch
    model = np.concatenate([body, *added])
    return model, {"supports": len(parts), "anchor": anchor, "depths": solved, "contacts": contacts,
                   "kept": len(body), "removed": int(remove.sum())}
