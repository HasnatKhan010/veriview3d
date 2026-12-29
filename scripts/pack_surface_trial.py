"""Prepare a compact experiment from a completed capture. No credentials or checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def pack(folder, target):
    report = json.loads((folder / 'capture_reconstruction_report.json').read_text())
    if report['status'] != 'artifact_produced' or report['heldout_photos_masks_cameras_used']:
        raise ValueError('Expected completed input-only reconstruction')
    meta = report['normalization']
    center, radius = np.array(meta['raw_center']), meta['raw_radius']
    cameras = report['cameras']
    views = np.array(cameras['normalized_world_to_camera'], dtype='f')[:, :3]
    k = np.array(cameras['intrinsics_512'], dtype='f')
    if views.shape not in [(4, 3, 4), (5, 3, 4)] or radius <= 0:
        raise ValueError('Expected four or five capture cameras and a positive radius')
    if k.shape != (len(views), 3, 3) or np.any(k[:, [0, 1], [0, 1]] <= 0):
        raise ValueError('Invalid intrinsics')
    def checked(name):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != report['output_file_sha256'][name]:
            raise ValueError(f'Capture file mismatch: {name}')
        return path
    model = checked('preview.splat')
    if model.stat().st_size != 32 * report['gaussian_count'] or not model.stat().st_size:
        raise ValueError('Invalid splat length')
    rgb, masks = [], []
    for i in range(1, len(views) + 1):
        with Image.open(checked(f'input_{i}_rgb512.png')) as image:
            rgb.append(np.array(image.convert('RGB')))
        with Image.open(checked(f'photo_{i}_mask.png')) as mask:
            w, h = (round(d * 512 / max(mask.size)) for d in mask.size)
            canvas = Image.new('L', (512, 512))
            canvas.paste(mask.convert('L').resize((w, h), Image.Resampling.NEAREST),
                         ((512 - w) // 2, (512 - h) // 2))
            masks.append(np.array(canvas) > 127)
    bounds = (np.array([meta['raw_lower'], meta['raw_upper']]) - center) / radius
    if not np.all(np.isfinite(views)) or not np.all(np.isfinite(k)) or not all(m.any() for m in masks):
        raise ValueError('Invalid camera or empty mask')
    np.savez_compressed(target, rgb=rgb, masks=masks, views=views, k=k, bounds=bounds.astype('f'),
                        baseline=np.fromfile(model, dtype=np.uint8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    pack(args.capture, args.target)
