"""Visibility and surface experiments on the frozen four/five photo packages."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial.transform import Rotation

from bundle_trial import refine_depth
from focal_trial import depth_surface, render
from surface_trial import accumulate, fit, gpu, weights


def extend_depth(z, masks):
    """Propagate local depth into gaps with normalized convolution and nearest-surface bounds."""
    result = z.copy()
    for out, depth, mask in zip(result, z, masks):
        distance, ids = distance_transform_edt(depth <= 0, return_indices=True)
        nearest = depth[tuple(ids)]
        filled = gaussian_filter(depth, 6)/gaussian_filter((depth > 0).astype(float), 6).clip(1e-8)
        holes = (depth <= 0) & mask & (distance < 24)
        out[holes] = np.clip(filled, nearest-.015, nearest+.015)[holes]
    return result


def view_weights(records, maps, views):
    """Discount grazing contributions, keeping at least one view at full weight."""
    xyz = gpu(records['xyz'])
    normals = gpu(Rotation.from_quat(np.roll(records['q'].astype(float)-128, -1, 1)).as_matrix()[:, :, 2])
    scores = []
    for (p, i, w), v in zip(maps, views):
        center = -v[:, 3] @ v[:, :3]
        direction = torch.nn.functional.normalize(center - xyz)
        cosine = (direction*normals).sum(-1).abs()
        mass = accumulate(i, w[:, None], len(records)).flatten()
        scores.append((.08+cosine.square())*mass/(mass+.08))
    scores = torch.stack(scores)
    scores = (.2+.8*scores/scores.amax(0).clamp_min(1e-6)).square()
    return [(p, i, w*score[i]) for (p, i, w), score in zip(maps, scores)]


def trial(case, archive, variants):
    data = np.load(case+'.npz')
    ba = np.load('bundle.npz')
    views, ks = gpu(ba[case+'_views']), gpu(data['prior'])
    images, masks = gpu(data['rgb'])/255, gpu(data['masks'])
    z = refine_depth(np.load('depths.npz')[case], ba[case+'_anchors'], data['masks'], images)
    extended = gpu(extend_depth(z.cpu().numpy(), data['masks']))
    info = {}
    for name, fill, sigma, angular, smooth in variants:
        records = depth_surface(data, views, ks, extended if fill else z, margin=.025, sigma=sigma)
        maps = [weights(records, v, k) for v,k in zip(views,ks)]
        if angular:
            maps = view_weights(records, maps, views)
        support = fit(records, maps, images, masks, smooth=True, smoothing=smooth)
        del maps
        print(case, name, len(records), support, flush=True)
        info[name] = dict(points=len(records), supported=support)
        render(records, case, name, archive)
        records.tofile(case+'_'+name+'.splat')
    return info


def run(variants, output):
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
        info = {case: trial(case, archive, variants) for case in ('box','flower')}
        info['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(info))


if __name__ == '__main__':
    run([('fill', True, .9, False, 1.), ('field', False, 1.8, False, 1.),
         ('blend', True, 1.8, False, 1.), ('angle', False, .9, True, 1.),
         ('combined', True, 1.8, True, .8)], 'vis.zip')
