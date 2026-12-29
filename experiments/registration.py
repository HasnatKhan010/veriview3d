"""Joint robust point-to-plane registration of already normalized RGB-D views."""
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def samples(z, mask, k, rgb, stride=3):
    valid = (z > 0) & mask.astype(bool)
    y, x = np.indices(z.shape)
    points = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(k).T * z[..., None]
    dy, dx = np.gradient(points, axis=(0, 1))
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=2)
    for axis in (0, 1):
        for step in (-1, 1):
            valid &= np.abs(z-np.roll(z, step, axis=axis)) < .025
    valid[[0,-1]] = False
    valid[:, [0,-1]] = False
    valid &= (length > 1e-9) & (x % stride == 0) & (y % stride == 0)
    return points[valid], normal[valid]/length[valid,None], rgb[valid].astype(float)/255


def register(views, ks, depths, masks, images, strength=1.):
    """Linearize small world-space pose increments, keeping the rig centered."""
    n = len(views)
    if not 0 < strength <= 1:
        raise ValueError('Expected a positive step up to one')
    if np.shape(views) != (n, 3, 4) or np.shape(ks) != (n, 3, 3):
        raise ValueError('Expected one calibrated pose per image')
    if depths.ndim != 3 or depths.shape[0] != n or masks.shape != depths.shape or images.shape != (*depths.shape, 3):
        raise ValueError('Unaligned depth, masks or images')
    if not all(np.isfinite(x).all() for x in (views, ks, depths, images)) or (depths < 0).any():
        raise ValueError('Invalid camera or depth data')
    base = np.asarray(views, dtype=float)
    clouds = [samples(*args) for args in zip(depths, masks, ks, images)]
    params = np.zeros((n, 6))

    def cameras():
        rotations = Rotation.from_rotvec(params[:, :3]).as_matrix()
        output = base.copy()
        output[:, :, :3] = base[:, :, :3] @ rotations.transpose(0, 2, 1)
        output[:, :, 3] -= (output[:, :, :3] @ params[:, 3:, None])[:, :, 0]
        return output

    history = []
    for _ in range(6):
        world, normals, trees = [], [], []
        for (xyz, normal, _), pose in zip(clouds, cameras()):
            world.append((xyz-pose[:, 3]) @ pose[:, :3])
            normals.append(normal @ pose[:, :3])
            trees.append(cKDTree(world[-1]))
        # Ridge terms suppress weakly observed directions and anchor the gauge.
        penalty = np.tile([18.,18.,18.,32.,32.,32.], n)/strength
        matrix = np.diag(penalty)
        rhs = -penalty*params.ravel()
        count = 0
        for i,j in combinations(range(n),2):
            if min(len(world[i]),len(world[j])) < 40:
                continue
            distance, b = trees[j].query(world[i])
            a = np.where(distance < .045)[0]
            b = b[a]
            if len(a) < 40:
                continue
            c = np.linalg.norm(clouds[i][2][a]-clouds[j][2][b], axis=1)
            agree = (normals[i][a]*normals[j][b]).sum(1)
            keep = (agree > .8) & (c < .3)
            a,b = a[keep],b[keep]
            if len(a) < 40:
                continue
            p,q = world[i][a],world[j][b]
            normal = (normals[i][a]+normals[j][b])/2
            residual = ((p-q)*normal).sum(1)
            weights = np.exp(-(c[keep]/.16)**2)/(1+(residual/.012)**2)
            jac = np.column_stack((np.cross(p,normal), normal, -np.cross(q,normal), -normal))
            idx = np.r_[i*6:i*6+6,j*6:j*6+6]
            matrix[np.ix_(idx,idx)] += jac.T @ (weights[:,None]*jac)
            rhs[idx] -= jac.T @ (weights*residual)
            count += len(a)
        history.append(count)
        if not count:
            break
        increment = np.linalg.solve(matrix,rhs).reshape(n,6)
        params = np.clip(params + .7*increment,-.02,.02)
    return cameras(), dict(pairs=history, delta=params.tolist())
