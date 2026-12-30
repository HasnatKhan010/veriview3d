"""CUDA surface experiment on packed capture outputs. Produces standard .splat files."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

FORMAT = np.dtype([('xyz', '<f4', 3), ('scale', '<f4', 3), ('rgba', 'u1', 4), ('q', 'u1', 4)])
SIZE = 512


def gpu(a):
    return torch.as_tensor(np.array(a, dtype='f'), device='cuda')


def project(points, view, k):
    camera = points @ view[:, :3].T + view[:, 3]
    z = camera[:, 2]
    return (camera @ k.T)[:, :2] / z[:, None].clamp_min(1e-6), z


def surface(bounds, masks, views, ks, resolution=224):
    # Intersect signed silhouette distances. Keep the largest connected object.
    sdf = gpu(np.stack([distance_transform_edt(m) - distance_transform_edt(~m) for m in masks]))
    lo, hi = bounds
    step = (hi - lo).max() / resolution
    axes = [torch.arange(a, b, float(step), device='cuda', dtype=torch.float32) for a, b in zip(lo, hi)]
    slabs = []
    for x in axes[0].split(12):
        grid = torch.stack(torch.meshgrid(x, *axes[1:], indexing='ij'), -1)
        score = torch.full((grid.numel() // 3,), torch.inf, device='cuda')
        for field, view, k in zip(sdf, views, ks):
            uv, z = project(grid.reshape(-1, 3), view, k)
            sample = F.grid_sample(field[None, None], (uv * (2 / 511) - 1)[None, None],
                                   align_corners=True).flatten()
            score = torch.minimum(score, torch.where(z > 0, sample, -1.))
        slabs.append(score.reshape(grid.shape[:-1]))
    field = torch.cat(slabs).cpu().numpy()
    return discs_from_field(field, step, lo)


def discs_from_field(field, step, lo):
    from skimage.measure import marching_cubes

    components, count = label(field > 0)
    if not count:
        raise ValueError('Empty silhouette intersection')
    keep = components == (np.bincount(components.ravel())[1:].argmax() + 1)
    field[~keep] = np.minimum(field[~keep], -0.25)
    smooth = gaussian_filter(np.clip(field, -4, 4), 0.9)
    xyz, _, normals, _ = marching_cubes(np.pad(smooth, 1, constant_values=-4), 0)
    # Rotate local +Z onto the outward normal. Thin discs cannot grow long spikes.
    axis = np.cross([0., 0., 1.], normals)
    angle = np.arccos(normals[:, 2].clip(-1, 1))
    axis[np.linalg.norm(axis, axis=1) < 1e-8] = [1, 0, 0]
    rotation = Rotation.from_rotvec(axis * (angle / np.linalg.norm(axis, axis=1))[:, None])
    records = np.zeros(len(xyz), dtype=FORMAT)
    records['xyz'] = (xyz - 1) * step + lo
    records['q'] = np.clip(np.rint(np.roll(rotation.as_quat(), 1, 1) * 128 + 128), 0, 255)
    records['scale'] = step * np.array([.78, .78, .22])
    records['rgba'][:, 3] = 235
    return records


def weights(records, view, k, size=SIZE):
    """Fixed front-to-back compositing weights, shared by fit and evaluation."""
    points = gpu(records['xyz'])
    uv, depth = project(points, view, k)
    rot = Rotation.from_quat(np.roll(records['q'].astype(float) - 128, -1, 1))
    axes = view[:, :3] @ gpu(rot.as_matrix()) * gpu(records['scale'])[:, None]
    jac = (k[:2] - uv[:, :, None] * k[2]) / depth[:, None, None].clamp_min(1e-6)
    proj = jac @ axes
    cov = proj @ proj.transpose(1, 2) + .3 * torch.eye(2, device='cuda')
    inv = torch.linalg.inv(cov)
    radius = (3 * cov.diagonal(dim1=1, dim2=2).amax(1).sqrt()).ceil().long()
    opacity = gpu(records['rgba'][:, 3]) / 255
    hits = []
    for low, high in zip([0, 4, 8, 16, 32, 64, 128, 256], [4, 8, 16, 32, 64, 128, 256, 512]):
        ids = torch.where((radius > low) & (radius <= high) & (depth > .001))[0]
        if not len(ids):
            continue
        line = torch.arange(-high, high + 1, device='cuda')
        offsets = torch.cartesian_prod(line, line)
        for batch in ids.split(max(1, 1500000 // len(offsets))):
            xy = uv[batch].round().long()[:, None] + offsets
            d = xy - uv[batch, None]
            a = opacity[batch, None] * torch.exp(-.5 * ((d @ inv[batch]) * d).sum(2))
            i, j = torch.where((a >= 1 / 255) & ((xy >= 0) & (xy < size)).all(2))
            hits.append((xy[i, j, 1] * size + xy[i, j, 0], batch[i], a[i, j]))
    if ((radius > 512) & (depth > .001)).any():
        raise ValueError('Unbounded projected Gaussian')
    pixel, point, alpha = [torch.cat(col) for col in zip(*hits)]
    order = depth[point].argsort()
    order = order[pixel[order].argsort(stable=True)]
    pixel, point, alpha = pixel[order], point[order], alpha[order].clamp_max(.999)
    # Exclusive segmented sum in double precision avoids loss across long scans.
    log_t = torch.log1p(-alpha.double())
    prefix = torch.cumsum(log_t, 0) - log_t
    unique, counts = pixel.unique_consecutive(return_counts=True)
    starts = counts.cumsum(0) - counts
    trans = (prefix - prefix[starts].repeat_interleave(counts)).exp().float()
    w = alpha * trans
    ok = w > 1e-5
    return pixel[ok], point[ok], w[ok]


def accumulate(index, values, length):
    return values.new_zeros(length, values.shape[1]).index_add_(0, index, values)


def edge_affinity(guide, neighbors, confidence, sigma):
    """Color-aware diffusion on a fixed spatial graph, with a uniform fallback."""
    if not 0 < sigma <= 1:
        raise ValueError("Invalid edge scale")
    distance = (guide[:, None] - guide[neighbors]).square().mean(-1, keepdim=True)
    support = confidence[:, None] * confidence[neighbors]
    weights = 1 - support + support / (1 + distance / sigma**2)
    return weights / weights.sum(1, keepdim=True)


def fit(records, maps, images, masks, iterations=100, prior=False, smooth=False, smoothing=1., edge_sigma=None):
    # Only visible contributions receive gradients. Freeze geometry and opacity.
    offset = images.shape[1] * images.shape[2]
    p, i, w = [torch.cat(col) for col in zip(*[(p + n * offset, i, w) for n, (p, i, w) in enumerate(maps)])]
    w = w[:, None]
    target = images.reshape(-1, 3)
    valid = masks.reshape(-1, 1)
    alpha = accumulate(p, w, len(target))
    mass = accumulate(i, w * valid[p], len(records))
    initial = accumulate(i, w * valid[p] * target[p], len(records)) / mass.clamp_min(1e-6)
    supported = mass[:, 0] > .005
    from scipy.spatial import cKDTree
    xyz = records['xyz']
    seen = supported.cpu().numpy()
    if not seen.any():
        raise ValueError('No supported points')
    nearest = cKDTree(xyz[seen]).query(xyz[~seen])[1]
    initial[~supported] = initial[supported][torch.as_tensor(nearest, device='cuda')]
    if prior:
        initial = gpu(records['rgba'][:, :3]) / 255
    if smooth:
        # Diffuse color on the surface, especially where supervision is weak.
        neighbors = cKDTree(xyz).query(xyz, k=13)[1][:, 1:]
        neighbors = torch.as_tensor(neighbors, device='cuda')
        confidence = mass / (mass + .15)
        if edge_sigma is not None:
            # Freeze affinities from the pre-fit colors. Unsupported samples
            # should still borrow from their neighbors across uncertain edges.
            guide = gpu(records['rgba'][:, :3]) / 255
            affinity = edge_affinity(guide, neighbors, confidence, edge_sigma)
    colors = initial.clone()
    for _ in range(iterations):
        error = (accumulate(p, w * colors[i], len(target)) - alpha * target) * valid
        grad = accumulate(i, error[p] * w, len(records))
        if smooth:
            adjacent = colors[neighbors]
            average = adjacent.mean(1) if edge_sigma is None else (adjacent * affinity).sum(1)
            laplacian = colors - average
            colors = (colors - .55 * confidence * grad / mass.clamp_min(.01)
                      - smoothing * (.64 - .47 * confidence) * laplacian).clamp(0, 1)
            continue
        colors = (colors - .95 * (grad / mass.clamp_min(.01) + (.035 if prior else .01) * (colors - initial))).clamp(0, 1)
    records['rgba'][:, :3] = (colors * 255).round().byte().cpu().numpy()
    return float(seen.mean())


def evaluate(records, maps, images, masks):
    colors = gpu(records['rgba'][:, :3]) / 255
    rows, scores = [], []
    for (p, i, w), ref, mask in zip(maps, images, masks):
        alpha = accumulate(p, w[:, None], SIZE ** 2).reshape(SIZE, SIZE, 1)
        out = (accumulate(p, w[:, None] * colors[i], SIZE ** 2).reshape_as(ref) + 1 - alpha).clamp(0, 1)
        fg = mask.bool()
        pred = alpha[..., 0] > .5
        iou = (pred & fg).sum() / (pred | fg).sum()
        mse = (out[fg] - ref[fg]).square().mean()
        # Interior gradient error penalizes missing edges and invented texture.
        inner = F.max_pool2d((1 - mask)[None, None], 5, 1, 2)[0, 0] == 0
        edge = torch.stack([torch.diff(out - ref, dim=d)[:511, :511].abs()[inner[:511, :511]].mean()
                            for d in (0, 1)]).mean()
        scores.append([float(-10 * mse.log10()), float(iou), float(edge)])
        rows.append(out)
    return rows, np.array(scores).mean(0).tolist()


def resample(baseline, maps, views, ks, masks):
    """Lift the opacity-weighted depth of each supported pixel to a small splat."""
    pieces = []
    xyz = gpu(baseline['xyz'])
    for (p, i, w), v, k, mask in zip(maps, views, ks, masks):
        _, z = project(xyz, v, k)
        moment = accumulate(p, torch.stack((w, w * z[i]), 1), SIZE ** 2)
        alpha, depth = moment.T
        ok = mask.flatten().bool() & (alpha > .5)
        pixel = torch.where(ok)[0]
        depth = depth[ok] / alpha[ok]
        ray = torch.stack((pixel % SIZE, pixel // SIZE, torch.ones_like(pixel)), 1).float()
        world = (ray @ torch.linalg.inv(k).T * depth[:, None] - v[:, 3]) @ v[:, :3]
        records = np.zeros(len(pixel), dtype=FORMAT)
        records['xyz'] = world.cpu().numpy()
        records['scale'] = (.65 * depth[:, None] / k[0, 0]).cpu().numpy()
        records['q'] = [255, 128, 128, 128]
        records['rgba'][:, 3] = 210
        pieces.append(records)
    return np.concatenate(pieces)


def split_visible(baseline, maps):
    """Subdivide visible ellipsoids, retaining original colors as a fit prior."""
    mass = sum(accumulate(i, w[:, None], len(baseline))[:, 0] for _, i, w in maps)
    chosen = (mass > 1).cpu().numpy() & (baseline['scale'].max(1) > .012)
    parents = baseline[chosen]
    children = np.repeat(parents, 8)
    rot = Rotation.from_quat(np.roll(parents['q'].astype(float) - 128, -1, 1))
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
    offset = .75 * parents['scale'][:, None, :] * corners
    children['xyz'] += (offset @ rot.as_matrix().transpose(0, 2, 1)).reshape(-1, 3)
    children['scale'] *= .57
    # Conserve integrated projected optical depth in the low-opacity limit.
    alpha = children['rgba'][:, 3].astype(float) / 255
    children['rgba'][:, 3] = np.rint(255 * (1 - (1 - alpha) ** (1 / (8 * .57 ** 2))))
    return np.concatenate((baseline[~chosen], children))


def reserved(records, name, archive):
    for row in json.loads(Path('box_views.json').read_text()):
        p, i, w = weights(records, gpu(row['view'])[:3], gpu(row['intrinsic']))
        rgba = gpu(records['rgba']) / 255
        rgba[:, 3] = 1
        result = accumulate(p, rgba[i] * w[:, None], SIZE ** 2).reshape(SIZE, SIZE, 4)
        filename = f"r_{row['frame_id']:03}.png"
        Image.fromarray((result.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(filename)
        archive.write(filename, f'{name}/{filename}')


def run(name, archive):
    data = np.load(name + '.npz', allow_pickle=False)
    views, ks, images, masks = map(gpu, [data['views'], data['k'], data['rgb'], data['masks']])
    images /= 255
    result = {'gpu': torch.cuda.get_device_name(), 'views': len(views),
              'metrics': ['input_fg_psnr_db', 'input_mask_iou', 'input_gradient_mae']}
    panels = [images * masks[..., None] + 1 - masks[..., None]]
    baseline = data['baseline'].view(FORMAT)
    for method in ['baseline', 'surface', 'resampled', 'split', 'regularized']:
        if method == 'baseline':
            records = baseline
        elif method in ('surface', 'regularized'):
            records = surface(data['bounds'], data['masks'], views, ks)
        else:
            records = lifted if method == 'resampled' else split
        print(name, method, len(records), flush=True)
        maps = [weights(records, v, k) for v, k in zip(views, ks)]
        if method == 'baseline':
            split = split_visible(records, maps)
            lifted = resample(records, maps, views, ks, masks)
        else:
            result[method + '_supported_fraction'] = fit(records, maps, images, masks, prior=method == 'split',
                                                        smooth=method == 'regularized')
            filename = f'{name}_{method}.splat'
            records.tofile(filename)
            archive.write(filename)
        renders, result[method] = evaluate(records, maps, images, masks)
        panels.append(torch.stack(renders))
        del maps
        if name == 'box':
            reserved(records, method, archive)
    rows = []
    for n, mask in enumerate(masks):
        y, x = torch.where(mask > 0)
        cx, cy = int((x.min() + x.max()) / 2), int((y.min() + y.max()) / 2)
        side = min(512, int(max(x.max() - x.min(), y.max() - y.min())) + 32)
        a, b = [max(0, min(512 - side, c - side // 2)) for c in (cx, cy)]
        row = torch.cat([block[n, b:b+side, a:a+side] for block in panels], dim=1)
        rows.append(np.array(Image.fromarray((row * 255).round().byte().cpu().numpy()).resize((1536, 256))))
    Image.fromarray(np.vstack(rows)).save(name + '.png')
    Path(name + '.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == '__main__':
    with ZipFile('surface_results.zip', 'w') as archive:
        for case in ('flower', 'box'):
            run(case, archive)
            for suffix in ('.json', '.png'):
                archive.write(case + suffix)
