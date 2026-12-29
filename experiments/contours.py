"""Use masked RGB-D observations to constrain cameras without reliable feature pairs."""
from itertools import permutations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def register(views, ks, depth, masks):
    """Penalize measured surface points that project outside another silhouette."""
    base = np.asarray(views, dtype=float)
    n = len(base)
    if depth.shape != masks.shape or len(depth) != n:
        raise ValueError('Incompatible input shapes')
    fields, samples = [], []
    for k, z, mask in zip(ks, depth, masks):
        fields.append(distance_transform_edt(~mask.astype(bool)))
        y, x = np.where((z > 0) & mask.astype(bool))
        if not len(x):
            return base.copy(), {'accepted': False, 'reason': 'missing depth'}
        ids = np.linspace(0, len(x)-1, min(1500, len(x)), dtype=int)
        y, x = y[ids], x[ids]
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
        samples.append(rays * z[y, x, None])

    def cameras(delta):
        # Anchor the world frame to camera zero.
        result = base.copy()
        shifts = delta.reshape(-1, 6)
        result[1:, :, :3] = Rotation.from_rotvec(shifts[:, :3]).as_matrix() @ base[1:, :, :3]
        result[1:, :, 3] += shifts[:, 3:]
        return result

    def violations(delta, held):
        cams = cameras(delta)
        points = [(p - v[:, 3]) @ v[:, :3] for p, v in zip(samples, cams)]
        errors = []
        for a, b in permutations(range(n), 2):
            sub = points[a][(np.arange(len(points[a])) % 5 == 0) == held]
            xyz = (sub @ cams[b, :, :3].T + cams[b, :, 3]) @ ks[b].T
            uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-5)
            edge = np.clip(uv, 0, np.array(fields[b].shape[::-1])-1)
            distance = map_coordinates(fields[b], edge.T[::-1], order=1)
            errors.append(distance + np.linalg.norm(uv-edge, axis=1))
        return np.concatenate(errors)

    init = np.zeros(6*(n-1))
    solution = least_squares(lambda d: np.r_[violations(d, False), d*800], init,
                             bounds=(-.035, .035), max_nfev=24, loss='soft_l1', f_scale=5)
    before, after = [np.mean(violations(d, True)) for d in (init, solution.x)]
    accept = bool(solution.success and after < .98 * before)
    return (cameras(solution.x) if accept else base.copy(),
            dict(accepted=accept, before=float(before), after=float(after), evaluations=solution.nfev))
