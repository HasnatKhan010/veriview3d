"""Fit three experimental models on CUDA. Operates only on the packed capture."""
from pathlib import Path
import numpy as np
import torch
from focal_trial import depth_surface
from surface_trial import fit, gpu, surface, weights


def refine(package, destination):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    destination.mkdir(exist_ok=False)
    with np.load(package, allow_pickle=False) as data:
        views, ks = gpu(data['views']), gpu(data['prior'])
        images, masks = gpu(data['rgb']) / 255, gpu(data['masks'])
        for name in ('exif', 'carved', 'clean'):
            records = (depth_surface(data, views, ks, gpu(data['depth']), margin=.025, cleanup=name == 'clean')
                       if name != 'exif' else surface(data['bounds'], data['masks'], views, ks))
            maps = [weights(records, v, k) for v, k in zip(views, ks)]
            support = fit(records, maps, images, masks, smooth=True)
            del maps
            records.tofile(destination / (name + '.splat'))
            print(name, len(records), 'points, supported fraction', support, flush=True)


if __name__ == '__main__':
    refine(Path('refine.npz'), Path('refined'))
