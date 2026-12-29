"""Close thin false foreground regions in depth, without contracting every surface."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from torch.nn.functional import max_pool2d

from bundle_trial import refine_depth
from focal_trial import depth_surface, render
from surface_trial import fit, gpu, weights


def envelope(depth, radius, limit):
    # Closing by depth raises narrow near-depth valleys surrounded by more
    # distant surfaces. Exclude unobserved rays even when the stencil bridges them.
    k = radius*2+1
    far = max_pool2d(depth, k, 1, radius)
    closed = -max_pool2d(-far, k, 1, radius)
    correction = (closed-depth).clamp(0, limit)
    return depth + correction * (depth>0)


def benchmark(case, archive):
    data = np.load(case+'.npz')
    ba = np.load('bundle.npz')
    views, ks = gpu(ba[case+'_views']), gpu(data['prior'])
    images, masks = gpu(data['rgb'])/255, gpu(data['masks'])
    z = refine_depth(np.load('depths.npz')[case], ba[case+'_anchors'], data['masks'], images)
    info = {}
    for name, radius, limit in [('narrow', 3, .05), ('valley', 7, .11), ('broad', 11, .16)]:
        modified = envelope(z, radius, limit)
        records = depth_surface(data, views, ks, modified, margin=.025)
        maps = [weights(records, v, k) for v,k in zip(views,ks)]
        support = fit(records, maps, images, masks, smooth=True)
        del maps
        info[name] = dict(points=len(records), supported=support)
        render(records, case, name, archive)
        records.tofile(case+'_'+name+'.splat')
    return info


if __name__ == '__main__':
    with ZipFile('envelope.zip', 'w', compression=ZIP_DEFLATED) as archive:
        info = {case: benchmark(case, archive) for case in ('box','flower')}
        info['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(info))
