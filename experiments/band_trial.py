"""Suppress sub-splat noise while retaining surface color differences at larger scales."""
from zipfile import ZIP_DEFLATED, ZipFile
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from focal_trial import render
from surface_trial import FORMAT, gpu


def bands(records):
    xyz = records['xyz']
    k = min(128, len(records))
    if k < 14:
        raise ValueError('Need 14 or more surface samples')
    indices = cKDTree(xyz).query(xyz, k=k)[1]
    normals = gpu(Rotation.from_quat(np.roll(records['q'].astype(float)-128, -1, 1)).as_matrix()[:, :, 2])
    rgb = gpu(records['rgba'][:, :3])/255
    band = []
    for start in range(0, len(records), 8192):
        idx = torch.as_tensor(indices[start:start+8192], device=rgb.device)
        alignment = (normals[idx] * normals[idx[:, :1]]).sum(-1).clamp_min(0).square()
        def average(n):
            w = alignment[:, :n, None]
            return (w * rgb[idx[:, :n]]).sum(1)/w.sum(1).clamp_min(1e-6)
        near = average(13)
        far = average(k)
        band.append(torch.stack([near-rgb[idx[:, 0]], near-far]))
    fine, medium = torch.cat(band, dim=1)
    return rgb, fine, medium


def adjust(records, layers, gain):
    rgb, fine, medium = layers
    corrected = rgb + .28*fine + gain*medium.clamp(-.14,.14)
    records['rgba'][:, :3] = (255*corrected.clamp(0,1)).round().byte().cpu().numpy()


def benchmark(case, archive):
    info = {}
    for base in ('opaque', 'rigid'):
        records = np.fromfile(case+'_'+base+'.splat', dtype=FORMAT)
        layers = bands(records)
        for gain in (.28,.52):
            name = base+str(round(gain*100))
            adjust(records, layers, gain)
            render(records, case, name, archive)
            records.tofile(case+'_'+name+'.splat')
            info[name] = dict(points=len(records), gain=gain, base=base)
    return info


if __name__ == '__main__':
    with ZipFile('bands.zip','w',compression=ZIP_DEFLATED) as archive:
        info = {case: benchmark(case, archive) for case in ('box','flower')}
        info['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json',json.dumps(info))
