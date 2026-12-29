"""CUDA depth optimization and rendering for the four/five-view bundle trial."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import torch

from focal_trial import depth_surface, render
from surface_trial import accumulate, fit, gpu, weights


def refine_depth(raw, anchors, masks, images):
    """Solve a guided quadratic depth field with sparse BA constraints by Jacobi iteration."""
    filled, valid = [], []
    for depth, mask in zip(raw, masks):
        if not np.any(depth > 0):
            raise ValueError('Missing depth support')
        distance, indices = distance_transform_edt(depth <= 0, return_indices=True)
        valid.append(mask & (distance <= 12))
        filled.append(depth[tuple(indices)])
    z0 = gpu(np.stack(filled))
    region = gpu(np.stack(valid))
    fidelity = .55 * (gpu(raw) > 0).float() + .02
    numerator = fidelity * z0
    if len(anchors):
        a = gpu(anchors)
        n, x, y = a[:, :3].round().long().T
        weight = 12 * a[:, 5]
        z = a[:, 4] + (a[:, 3] - a[:, 4]).clamp(-.06, .06)
        numerator.index_put_((n, y, x), weight * z, accumulate=True)
        fidelity.index_put_((n, y, x), weight, accumulate=True)
    stencil = []
    for dim in (1, 2):
        for step in (-1, 1):
            def shift(t):
                return t.roll(step, dim)
            color = (images - shift(images)).square().sum(-1)
            weight = 2.0 * region * shift(region) * torch.exp(-color/.045 - ((z0-shift(z0))/.06).square())
            weight.select(dim, 0 if step == 1 else -1).zero_()
            stencil.append((dim, step, weight))
    divisor = fidelity + sum(w for _, _, w in stencil)
    z = z0
    for _ in range(60):
        z = (numerator + sum(w * z.roll(step, dim) for dim, step, w in stencil)) / divisor
    return z * region


def detail_fit(records, maps, images, masks):
    """Refit well-observed colors with less smoothing across strong color boundaries."""
    p, i, w = [torch.cat(col) for col in zip(*[(p+n*512**2, i, w) for n, (p, i, w) in enumerate(maps)])]
    w = w[:, None]
    target, mask = images.reshape(-1, 3), masks.reshape(-1, 1)
    alpha = accumulate(p, w, len(target))
    mass = accumulate(i, w * mask[p], len(records))
    initial = gpu(records['rgba'][:, :3]) / 255
    nb = cKDTree(records['xyz']).query(records['xyz'], k=9)[1][:, 1:]
    nb = torch.as_tensor(nb, device='cuda')
    guide = torch.exp(-(initial[:, None] - initial[nb]).square().sum(2) / .035)
    guide /= guide.sum(1, keepdim=True).clamp_min(1e-6)
    trust = mass / (mass + .08)
    colors = initial.clone()
    for _ in range(35):
        error = (accumulate(p, w * colors[i], len(target)) - alpha * target) * mask
        gradient = accumulate(i, w * error[p], len(records)) / mass.clamp_min(.015)
        smooth = colors - (colors[nb] * guide[..., None]).sum(1)
        colors = (colors - .55 * trust * gradient - .055 * smooth - .08 * (colors-initial)).clamp(0, 1)
    records['rgba'][:, :3] = (colors * 255).round().byte().cpu().numpy()


def reconstruct(data, raw, adjusted, anchors, methods):
    k = gpu(data['prior'])
    images, masks = gpu(data['rgb']) / 255, gpu(data['masks'])
    depth = refine_depth(raw, anchors, data['masks'], images)
    if 'detail' in methods and (methods.index('detail') == 0 or methods[methods.index('detail')-1] != 'optimized'):
        raise ValueError('Detail refit requires the optimized surface')
    for variant in methods:
        if variant == 'detail':
            detail_fit(records, maps, images, masks)
        else:
            views = gpu(data['views'] if variant == 'control' else adjusted)
            z = depth if variant in ('optimized', 'compact') else gpu(raw)
            records = depth_surface(data, views, k, z, margin=.025,
                                    resolution=176 if variant == 'compact' else 224)
            maps = [weights(records, v, intrinsic) for v, intrinsic in zip(views, k)]
            support = fit(records, maps, images, masks, smooth=True)
        yield variant, records, support


def benchmark(case, archive):
    info = {}
    with np.load(case+'.npz') as data, np.load('bundle.npz') as ba, np.load('depths.npz') as depth:
        for variant, records, support in reconstruct(data, depth[case], ba[case+'_views'],
                                                     ba[case+'_anchors'], ['control','bundle','optimized','detail']):
            info[variant] = dict(points=len(records), support=support)
            print(case, variant, len(records), flush=True)
            render(records, case, variant, archive)
            if variant != 'control':
                file = case+'_'+variant+'.splat'
                records.tofile(file)
                archive.write(file)
    return info


if __name__ == '__main__':
    with ZipFile('matched.zip', 'w', compression=ZIP_DEFLATED) as archive:
        report = {case: benchmark(case, archive) for case in ('box','flower')}
        report['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(report))
        print(report)
