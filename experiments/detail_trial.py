"""Compare depth carving and sampling density using fixed input camera fits."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from bundle_trial import refine_depth
from contours import register
from depth_support import carving_margin
from focal_trial import depth_surface, render
from local_contrast import enhance
from surface_trial import fit, gpu, weights

CONTRAST = {'light': .4, 'crisp': .8, 'selective': .9, 'strong': 1.7}
METHODS = ('optimized', 'tight', 'adaptive', 'dense', 'contours', 'slack', 'wide', 'coarse', 'gentle', *CONTRAST)


def build(data, raw, adjusted, anchors, methods):
    ks = gpu(data['prior'])
    images, masks = gpu(data['rgb'])/255, gpu(data['masks'])
    depth = refine_depth(raw, anchors, data['masks'], images)
    margins = gpu(carving_margin(depth.cpu().numpy(), raw, data['masks']))
    for mode in methods:
        if mode not in METHODS:
            raise ValueError(mode)
        views, surface = gpu(adjusted), depth
        margin = {'slack': .04, 'wide': .055, 'tight': .004}.get(mode, .025)
        if mode in ('adaptive', 'dense'):
            # Never turn a missing measurement into an observed one.
            surface = torch.where(depth > 0, (depth - margins).clamp_min(.0001), 0)
            margin = 0.
        if mode == 'contours':
            registered, info = register(adjusted, data['prior'], raw, data['masks'])
            print('outline registration', info, flush=True)
            views = gpu(registered)
        resolution = 176 if mode == 'coarse' or mode in CONTRAST else 224
        records = depth_surface(data, views, ks, surface, margin=margin,
                                resolution=320 if mode == 'dense' else resolution)
        maps = [weights(records, v, k) for v, k in zip(views, ks)]
        supported = fit(records, maps, images, masks, smooth=True, smoothing=.6 if mode == 'gentle' else 1.)
        if mode in CONTRAST:
            enhance(records, maps, masks, CONTRAST[mode], selective=mode in ('selective', 'strong'))
        del maps
        yield mode, records, supported


def benchmark(case, archive):
    report = {}
    with np.load(case+'.npz') as data, np.load('bundle.npz') as ba, np.load('depths.npz') as depth:
        for mode, records, supported in build(data, depth[case], ba[case+'_views'], ba[case+'_anchors'], METHODS):
            print(case, mode, len(records), supported, flush=True)
            report[mode] = dict(points=len(records), supported=supported)
            render(records, case, mode, archive)
    return report


if __name__ == '__main__':
    with ZipFile('detail_trial.zip', 'w', compression=ZIP_DEFLATED) as archive:
        report = {case: benchmark(case, archive) for case in ('box', 'flower')}
        report['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(report))
