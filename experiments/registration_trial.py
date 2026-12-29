"""Fit geometry to the input depth observations and test on fixed novel views."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch

from registration import register
from bundle_trial import refine_depth
from focal_trial import depth_surface, render
from surface_trial import fit, gpu, weights


def benchmark(case, archive):
    data = np.load(case+'.npz')
    ba = np.load('bundle.npz')
    raw = np.load('depths.npz')[case]
    initial, ks = ba[case+'_views'], gpu(data['prior'])
    images, masks = gpu(data['rgb'])/255, gpu(data['masks'])
    z = refine_depth(raw, ba[case+'_anchors'], data['masks'], images)
    info = {}
    for name, strength in [('rigid',1.),('damped',.15)]:
        cameras, trace = register(initial,data['prior'],raw,data['masks'],data['rgb'],strength)
        views = gpu(cameras)
        records = depth_surface(data, views, ks, z, margin=.025)
        maps = [weights(records, v, k) for v,k in zip(views,ks)]
        support = fit(records, maps, images, masks, smooth=True)
        del maps
        info[name] = dict(points=len(records), supported=support, trace=trace)
        render(records, case, name, archive)
        records.tofile(case+'_'+name+'.splat')
    return info


if __name__ == '__main__':
    with ZipFile('registration.zip', 'w', compression=ZIP_DEFLATED) as archive:
        info = {case: benchmark(case, archive) for case in ('box','flower')}
        info['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(info))
