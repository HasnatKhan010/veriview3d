"""Recover local contrast on observed surface patches, without moving geometry."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from surface_trial import accumulate, gpu


def enhance(records, maps, masks, amount=.8, selective=False):
    """Use a tangent-aware neighborhood and feather detail near uncertain color."""
    support = []
    for (p, i, w), mask in zip(maps, masks):
        support.append(accumulate(i, (w * mask.reshape(-1)[p])[:, None], len(records)))
    mass = torch.stack(support).sum(0)
    rgb = gpu(records['rgba'][:, :3])/255
    xyz = records['xyz']
    if len(records) < 2:
        return
    neighbors = cKDTree(xyz).query(xyz, k=min(48, len(records)))[1]
    index = torch.as_tensor(neighbors, device=rgb.device)
    normals = gpu(Rotation.from_quat(np.roll(records['q'].astype(float)-128, -1, 1)).as_matrix()[:, :, 2])
    alignment = (normals[:, None] * normals[index]).sum(-1).clamp(0, 1)
    weight = alignment.square()[..., None] * (mass[index]/(mass[index]+.05))
    mean = (weight*rgb[index]).sum(1) / weight.sum(1).clamp_min(1e-6)
    gain = amount * mass/(mass+.18)
    if selective:
        # Use differences at a larger scale to reject high-frequency noise.
        span = torch.linalg.vector_norm(mean-rgb,dim=1,keepdim=True)
        contrast = (span/.14).clamp(0,1)
        supported = (mass/(mass+.4))
        gain = (amount * contrast.square() * supported - .28 * (1-contrast))
    output = rgb + gain * (rgb-mean).clamp(-.12,.12)
    records['rgba'][:, :3] = (output.clamp(0,1)*255).round().byte().cpu().numpy()
