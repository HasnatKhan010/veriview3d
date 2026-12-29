"""Depth-gated, regularized bundle adjustment. Only capture observations enter the fit."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree


def rays(uv, k):
    return np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T


def select_pairs(matches, views, ks, depths):
    """Reject occluded/ambiguous matches and keep one rotation per image pair."""
    edges = []
    for i, j in combinations(range(len(views)), 2):
        rows = matches[(matches[:, 0] == i) & (matches[:, 1] == j)]
        if not len(rows):
            continue
        world, zs = [], []
        for camera, xy in [(i, rows[:, 3:5]), (j, rows[:, 5:7])]:
            x, y = np.rint(xy).astype(int).T
            z = depths[camera, y, x]
            view = views[camera]
            world.append((rays(xy, ks[camera]) * z[:, None] - view[:, 3]) @ view[:, :3])
            zs.append(z)
        delta = world[0] - world[1]
        ok = (np.min(zs, axis=0) > 0) & (np.linalg.norm(delta, axis=1) < .135)
        candidates = []
        for turn in range(4):
            ids = np.flatnonzero(ok & (rows[:, 2] == turn))
            if len(ids) < 6:
                continue
            # Short-range consensus tolerates small camera and depth biases.
            neighbors = cKDTree(delta[ids]).query_ball_point(delta[ids], .038)
            ids = ids[max(neighbors, key=len)]
            unique = {}
            for idx in ids[np.argsort(-rows[ids, 7])]:
                unique.setdefault(tuple((rows[idx, 3:5] // 5).astype(int)), idx)
            ids = np.array(list(unique.values())[:120])
            if len(ids) < 6 or min(np.linalg.norm(np.ptp(rows[ids, s:s+2], axis=0)) for s in (3, 5)) < 32:
                continue
            candidates.append(ids)
        if candidates:
            ids = max(candidates, key=len)
            edges.append(np.column_stack((rows[ids], zs[0][ids], zs[1][ids])))
    return edges


def adjust(views, ks, edges):
    """Jointly fit two-view landmarks and SE(3) corrections with depth and pose priors."""
    base = np.asarray(views, dtype=float)
    ks = np.asarray(ks, dtype=float)
    if not edges:
        return base.copy(), np.empty((0, 6)), {'accepted': False, 'reason': 'no reliable edges'}
    train = np.concatenate([a[np.arange(len(a)) % 5 != 0] for a in edges])
    held = np.concatenate([a[::5] for a in edges])
    n, m = len(base), len(train)
    ids = train[:, :2].astype(int)
    pixels = train[:, 3:7].reshape(m, 2, 2)
    depths = train[:, 8:10]
    uv1 = np.concatenate((pixels, np.ones((m, 2, 1))), axis=2)
    local = (np.linalg.inv(ks)[ids] @ uv1[..., None])[..., 0] * depths[..., None]
    start = (base[ids, :, :3].swapaxes(-1, -2) @ (local - base[ids, :, 3])[..., None])[..., 0].mean(1)

    def pose(parameters):
        delta = parameters[:6*n].reshape(n, 6)
        result = base.copy()
        result[:, :, :3] = Rotation.from_rotvec(delta[:, :3]).as_matrix() @ base[:, :, :3]
        result[:, :, 3] += delta[:, 3:]
        return result

    def residual(parameters):
        cams = pose(parameters)[ids]
        points = parameters[6*n:].reshape(m, 3)
        camera = (cams[..., :3] @ points[:, None, :, None])[..., 0] + cams[..., 3]
        projected = (ks[ids] @ camera[..., None])[..., 0]
        err = projected[..., :2] / projected[..., 2:].clip(1e-5) - pixels
        dz = (camera[..., 2] - depths) / .025
        prior = parameters[:6*n].reshape(n, 6) / np.array([.023]*3 + [.018]*3)
        return np.r_[np.concatenate((err / 1.25, dz[..., None]), axis=2).ravel(), prior.ravel()]

    pattern = lil_matrix((6*m + 6*n, 6*n + 3*m), dtype=int)
    for row, pair in enumerate(ids):
        for slot, camera in enumerate(pair):
            first = 6*row + 3*slot
            pattern[first:first+3, 6*camera:6*camera+6] = 1
            pattern[first:first+3, 6*n+3*row:6*n+3*row+3] = 1
    for i in range(6*n):
        pattern[6*m+i, i] = 1
    limits = np.r_[np.tile([.055]*3 + [.04]*3, n), np.full(3*m, np.inf)]
    sol = least_squares(residual, np.r_[np.zeros(6*n), start.ravel()], jac_sparsity=pattern.tocsr(),
                        bounds=(-limits, limits), loss='soft_l1', f_scale=1.5, x_scale='jac', max_nfev=80)
    fitted = pose(sol.x)
    # Unobserved cameras retain their exact input parameters.
    unused = sorted(set(range(n)) - set(ids.ravel()))
    fitted[unused] = base[unused]

    def validation(cams):
        errors = []
        for direction in (0, 1):
            a, b = held[:, [direction, 1-direction]].astype(int).T
            pair = held[:, 3:7].reshape(-1, 2, 2)
            ray = np.column_stack((pair[:, direction], np.ones(len(a))))
            xyz = (np.linalg.inv(ks[a]) @ ray[..., None])[..., 0] * held[:, 8+direction, None]
            world = cams[a, :, :3].transpose(0, 2, 1) @ (xyz - cams[a, :, 3])[..., None]
            pred = (ks[b] @ (cams[b, :, :3] @ world + cams[b, :, 3:4]))[..., 0]
            errors.extend(np.linalg.norm(pred[:, :2]/pred[:, 2:].clip(1e-5)-pair[:, 1-direction], axis=1))
        return float(np.median(errors))

    before, after = validation(base), validation(fitted)
    accepted = bool(sol.success and np.isfinite(after) and after < before)
    info = dict(accepted=accepted, train=m, validation=len(held), frozen=unused,
                median_before_px=before, median_after_px=after, evaluations=sol.nfev,
                edges={f'{int(e[0,0])}-{int(e[0,1])}': len(e) for e in edges})
    if not accepted:
        return base.copy(), np.empty((0, 6)), info
    points = sol.x[6*n:].reshape(m, 3)
    zfit = (fitted[ids, 2, :3] * points[:, None]).sum(-1) + fitted[ids, 2, 3]
    return fitted, np.column_stack((ids.ravel(), pixels.reshape(-1, 2), zfit.ravel(),
                                    depths.ravel(), np.repeat(train[:, 7], 2))), info
