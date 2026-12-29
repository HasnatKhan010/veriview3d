"""Explore optical thickness and projected footprint under fixed geometry."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch

from bundle_trial import refine_depth
from focal_trial import depth_surface, render
from surface_trial import fit, gpu, weights

# width, normal thickness, opacity in bytes, color diffusion multiplier
TRIALS = {
    'thin': (.95, .5, 235, 1.),
    'coverage': (1.15, 1., 180, 1.),
    'optical': (1.22, .65, 158, .65),
    'antialias': (1.10, .75, 205, .75),
    'opaque': (.9, 1., 250, 1.25),
}


def benchmark(case, archive):
    data = np.load(case+'.npz')
    ba = np.load('bundle.npz')
    views, ks = gpu(ba[case+'_views']), gpu(data['prior'])
    images, masks = gpu(data['rgb'])/255, gpu(data['masks'])
    z = refine_depth(np.load('depths.npz')[case], ba[case+'_anchors'], data['masks'], images)
    base = depth_surface(data, views, ks, z, margin=.025)
    info = {}
    for name, (width, thickness, opacity, strength) in TRIALS.items():
        records = base.copy()
        records['scale'] *= [width, width, thickness]
        records['rgba'][:, 3] = opacity
        maps = [weights(records, v, k) for v,k in zip(views,ks)]
        support = fit(records, maps, images, masks, smooth=True, smoothing=strength)
        del maps
        info[name] = dict(points=len(records), supported=support)
        render(records, case, name, archive)
        records.tofile(case+'_'+name+'.splat')
    return info


if __name__ == '__main__':
    with ZipFile('optical.zip', 'w', compression=ZIP_DEFLATED) as archive:
        info = {case: benchmark(case, archive) for case in ('box','flower')}
        info['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(info))
