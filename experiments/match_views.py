"""Run dense LoFTR correspondence extraction on object crops with foreground filtering only."""
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kornia.feature import LoFTR

SIZE = 448


def crop(rgb, mask):
    y, x = np.where(mask)
    center = np.array([x.min()+x.max(), y.min()+y.max()]) * .5
    scale = float(max(np.ptp(x), np.ptp(y)) + 24) / SIZE
    axis = torch.arange(SIZE, device='cuda') - (SIZE - 1) / 2
    grid = torch.stack(torch.meshgrid(axis, axis, indexing='xy'), -1)
    grid = grid * scale + torch.as_tensor(center, device='cuda', dtype=torch.float32)
    gray = rgb @ np.array([.299, .587, .114]) / 255
    image = torch.as_tensor(gray, device='cuda', dtype=torch.float32)
    patch = F.grid_sample(image[None,None], grid[None] * (2 / 511) - 1, align_corners=True)
    return patch, center, scale


def original(points, center, scale, turns):
    xy = points - (SIZE - 1) / 2
    for _ in range(turns):
        xy = np.column_stack((-xy[:, 1], xy[:, 0]))
    return xy * scale + center


@torch.inference_mode()
def match(model, rgb, masks):
    crops = [crop(im, mask) for im, mask in zip(rgb, masks)]
    rows = []
    for i, j in itertools.combinations(range(len(crops)), 2):
        a, ca, sa = crops[i]
        b, cb, sb = crops[j]
        for turn in range(4):
            pred = model({'image0': a, 'image1': torch.rot90(b, turn, (-2, -1)).contiguous()})
            conf = pred['confidence'].cpu().numpy()
            xy = original(pred['keypoints0'].cpu().numpy(), ca, sa, 0)
            uv = original(pred['keypoints1'].cpu().numpy(), cb, sb, turn)
            keep = conf >= .45
            for pts, mask in [(xy, masks[i]), (uv, masks[j])]:
                x, y = np.rint(pts).astype(int).T
                keep &= (x >= 0) & (x < 512) & (y >= 0) & (y < 512)
                keep &= mask[y.clip(0,511), x.clip(0,511)]
            rows.append(np.column_stack((np.tile([i, j, turn], (len(conf),1)),xy,uv,conf))[keep])
        print(i, j, [len(r) for r in rows[-4:]], flush=True)
    return np.vstack(rows)


def load_model():
    url = 'https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt'
    digest = '21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec'
    model = LoFTR(pretrained=None)
    path = Path('outdoor.ckpt')
    if not path.exists():
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest, progress=False)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected LoFTR checkpoint')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
    return model.eval().cuda()


if __name__ == '__main__':
    model = load_model()
    results = {}
    for name in ('box','flower'):
        with np.load(name+'.npz', allow_pickle=False) as data:
            results[name] = match(model, data['rgb'], data['masks'])
    np.savez_compressed('matches.npz', **results)
