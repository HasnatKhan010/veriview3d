"""Two-object, fixed-pose ablation of an EXIF focal prior in a surface renderer."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
import torch

from surface_trial import FORMAT, SIZE, accumulate, fit, gpu, surface, weights


def render(records, case, variant, archive):
    rgba = gpu(records['rgba']) / 255
    rgba[:, 3] = 1
    for camera in json.loads(Path(case + '_views.json').read_text()):
        p, i, w = weights(records, gpu(camera['view'])[:3], gpu(camera['intrinsic']))
        image = accumulate(p, rgba[i] * w[:, None], SIZE ** 2).reshape(SIZE, SIZE, 4)
        png = Image.fromarray((image.clamp(0, 1) * 255).round().byte().cpu().numpy())
        filename = f"r_{camera['frame_id']:03}.png"
        png.save(filename)
        archive.write(filename, f'{case}/{variant}/{filename}')


def depth_surface(data, views, ks, depths, margin, cleanup=False, resolution=224, tolerance=0.,
                  gap_radius=0, gap_padding=2):
    """Carve predicted free space, leaving a safety margin in normalized scene units."""
    from scipy.ndimage import distance_transform_edt
    from torch.nn.functional import grid_sample
    from surface_trial import discs_from_field, project
    from mask_gaps import gap_clearance

    fields = gpu(np.stack([distance_transform_edt(m) - distance_transform_edt(~m)
                           for m in data['masks']]))
    if gap_radius:
        gaps = gpu(np.stack([gap_clearance(m, gap_radius, gap_padding) for m in data["masks"]]))
    lo, hi = data['bounds']
    step = (hi - lo).max() / resolution
    axes = [torch.arange(a, b, float(step), device='cuda', dtype=torch.float32) for a, b in zip(lo, hi)]
    slabs = []
    for x in axes[0].split(12):
        grid = torch.stack(torch.meshgrid(x, *axes[1:], indexing='ij'), -1)
        score = torch.full((grid.numel() // 3,), torch.inf, device='cuda')
        if tolerance:
            second = score.clone()
            near = -score
        if gap_radius:
            clearance_limit = score.clone()
        for index, (field, view, k, depth) in enumerate(zip(fields, views, ks, depths)):
            uv, z = project(grid.reshape(-1, 3), view, k)
            coords = (uv * (2 / 511) - 1)[None, None]
            silhouette = grid_sample(field[None, None], coords, align_corners=True).flatten()
            if gap_radius:
                free = grid_sample(gaps[index][None, None], coords, align_corners=True).flatten()
                clearance_limit = torch.minimum(clearance_limit, free)
            observed = grid_sample(depth[None, None], coords, mode='nearest', align_corners=True).flatten()
            clearance = (z - observed + margin) * k[0, 0] / z.clamp_min(.001)
            candidate = torch.where(observed > 0, torch.minimum(silhouette, clearance), silhouette)
            candidate = torch.where(z > 0, candidate, -1.)
            if tolerance:
                # Do not recover points behind a camera or outside its image.
                visible = (z > 0) & ((uv >= 0) & (uv <= 511)).all(dim=1)
                candidate = torch.where(visible, candidate, -tolerance - 1.)
                second = torch.minimum(second, torch.maximum(score, candidate))
                # Only restore points in a thin band of guided foreground depth.
                band = (.032 - (z - observed).abs()) * k[0, 0] / z.clamp_min(.001)
                near = torch.maximum(near, torch.where((observed > 0) & (z > 0), band, -torch.inf))
            score = torch.minimum(score, candidate)
        if tolerance:
            recovery = torch.minimum(torch.minimum(second, near), score + tolerance)
            score = torch.maximum(score, recovery)
        if gap_radius:
            # The one-view recovery band must not fill the core of a visible gap.
            score = torch.minimum(score, clearance_limit)
        slabs.append(score.reshape(grid.shape[:-1]))
    field = torch.cat(slabs).cpu().numpy()
    if cleanup:
        # Remove narrow webs left around unreliable depth borders before meshing.
        from scipy.ndimage import grey_opening, grey_closing
        field = grey_closing(grey_opening(field, size=7), size=5)
    return discs_from_field(field, step, lo)


def run(case, archive):
    data = np.load(case + '.npz', allow_pickle=False)
    views = gpu(data['views'])
    images, masks = gpu(data['rgb']) / 255, gpu(data['masks'])
    info = {}
    depths = gpu(np.load('depths.npz', allow_pickle=False)[case])
    for variant in ['baseline', 'estimated', 'exif', 'carved', 'clean']:
        if variant == 'baseline':
            records = data['baseline'].view(FORMAT)
        else:
            ks = gpu(data['prior' if variant in ('exif', 'carved', 'clean') else 'k'])
            records = (depth_surface(data, views, ks, depths, margin=.025, cleanup=variant == 'clean')
                       if variant in ('carved', 'clean')
                       else surface(data['bounds'], data['masks'], views, ks))
            maps = [weights(records, v, k) for v, k in zip(views, ks)]
            info[variant] = dict(count=len(records), supported=fit(records, maps, images, masks, smooth=True))
            del maps
            if variant in ('exif', 'carved', 'clean'):
                filename = case + '_' + variant + '.splat'
                records.tofile(filename)
                archive.write(filename)
        print(case, variant, len(records), flush=True)
        render(records, case, variant, archive)
    return info


if __name__ == '__main__':
    with ZipFile('focal.zip', 'w', compression=ZIP_DEFLATED) as archive:
        results = {case: run(case, archive) for case in ('box', 'flower')}
        results['gpu'] = torch.cuda.get_device_name()
        archive.writestr('fit.json', json.dumps(results))
        print(results)
