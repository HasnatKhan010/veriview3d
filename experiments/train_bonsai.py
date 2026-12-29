"""Train a new Gaussian scene using the Bonsai COLMAP reconstruction and calibrated RGB."""
import json
import math
import time
from pathlib import Path

import cv2
import gsplat
import numpy as np
import pycolmap
import torch
from gsplat.strategy import DefaultStrategy
from scipy.spatial import cKDTree

STEPS = 7000


def load():
    scene = pycolmap.Reconstruction('bonsai/sparse/0')
    cams = sorted(scene.images.values(), key=lambda im: im.name)
    print(scene.summary(), flush=True)
    poses = np.array([im.cam_from_world().matrix() for im in cams])
    centers = np.linalg.inv(np.stack([np.vstack((v, [0, 0, 0, 1])) for v in poses]))[:, :3, 3]
    origin = centers.mean(0)
    radius = np.linalg.norm(centers-origin, axis=1).max()
    poses[:, :, 3] = (poses[:, :, 3] + poses[:, :, :3] @ origin) / radius
    pts = list(scene.points3D.values())
    xyz = (np.array([p.xyz for p in pts]) - origin) / radius
    rgb = np.array([p.color for p in pts]) / 255
    photos, ks = [], []
    for im in cams:
        camera = scene.cameras[im.camera_id]
        if camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise ValueError(camera)
        raw = cv2.imread(str(Path('bonsai/images_2') / im.name))
        w = 960
        h = round(w * camera.height / camera.width)
        photos.append(cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        ks.append(np.diag([w/camera.width, h/camera.height, 1]) @ camera.calibration_matrix())
    mat = np.tile(np.eye(4), (len(cams), 1, 1))
    mat[:, :3] = poses
    np.savez('poses.npz', views=mat, ks=ks, size=[w,h], names=[im.name for im in cams])
    return xyz, rgb, torch.tensor(np.stack(photos), device='cuda'), cuda(mat), cuda(ks)


def cuda(x):
    return torch.as_tensor(np.asarray(x), device='cuda', dtype=torch.float32)


def initialize(xyz, rgb):
    dist = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    scale = np.sqrt(np.mean(dist**2, axis=1)).clip(1e-5, .1)
    n = len(xyz)
    tensors = {
        'means': (cuda(xyz), .00016),
        'quats': (torch.randn(n, 4, device='cuda'), .001),
        'scales': (cuda(np.log(scale))[:, None].repeat(1, 3), .005),
        'opacities': (torch.full((n,), -2.197, device='cuda'), .05),
        'sh0': (cuda((rgb[:, None] - .5) / .28209479), .0025),
        'shN': (torch.zeros(n, 8, 3, device='cuda'), .000125),
    }
    params = torch.nn.ParameterDict({key: torch.nn.Parameter(t) for key, (t, _) in tensors.items()})
    optim = {key: torch.optim.Adam([params[key]], lr=lr, eps=1e-15, fused=True)
             for key, (_, lr) in tensors.items()}
    return params, optim


def train():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    xyz, rgb, photos, views, ks = load()
    n, h, w, _ = photos.shape
    params, optim = initialize(xyz, rgb)
    strategy = DefaultStrategy(refine_start_iter=300, refine_stop_iter=4900,
                               reset_every=2500, refine_every=100, grow_grad2d=.00025)
    strategy.check_sanity(params, optim)
    state = strategy.initialize_state(scene_scale=1.)
    train_ids = np.flatnonzero(np.arange(n) % 8)
    order = []
    start = time.monotonic()

    def draw(i, degree):
        return gsplat.rasterization(
            params['means'], params['quats'], params['scales'].exp(),
            params['opacities'].sigmoid(), torch.cat([params['sh0'], params['shN']], 1),
            views[i:i+1], ks[i:i+1], w, h, sh_degree=degree, packed=False, near_plane=.02)

    for step in range(1, STEPS+1):
        if not order:
            order = rng.permutation(train_ids).tolist()
        i = order.pop()
        image, _, info = draw(i, min(2, step//800))
        strategy.step_pre_backward(params, optim, state, step, info)
        loss = (image[0] - photos[i]/255.).abs().mean()
        loss.backward()
        optim['means'].param_groups[0]['lr'] = .00016 * .02**(step/STEPS)
        for opt in optim.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if len(params['means']) > 620000:
            strategy.refine_stop_iter = step
        strategy.step_post_backward(params, optim, state, step, info, packed=False)
        if step % 250 == 0 or step == 1:
            print(step, len(params['means']), round(loss.item(), 5), round(time.monotonic()-start, 1), flush=True)
        if step in (2000, STEPS):
            with torch.no_grad():
                scores = {}
                for j in range(0, n, 8):
                    pred = draw(j, 2)[0][0].clamp(0, 1)
                    scores[j] = -10 * math.log10((pred - photos[j]/255.).square().mean().item())
                    cv2.imwrite(f'view{j}.png', (pred*255).round().byte().cpu().numpy()[:, :, ::-1])
                report = dict(step=step, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                              gsplat=gsplat.__version__, input_points=len(xyz), photos=n,
                              points=len(params['means']), psnr=scores, mean_db=np.mean(list(scores.values())))
                print(report, flush=True)
                Path(f'report{step}.json').write_text(json.dumps(report, indent=2))
                np.savez('model.npz', **{k: t.cpu().numpy() for k, t in params.items()})


if __name__ == '__main__':
    train()
