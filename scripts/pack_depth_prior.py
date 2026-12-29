"""Add normalized foreground-only depth priors to the existing local camera packages."""
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def depth_prior(folder, package):
    report = json.loads((folder / 'capture_reconstruction_report.json').read_text())
    path = folder / 'depth_camera.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['output_file_sha256'][path.name]:
        raise ValueError('Depth checksum differs')
    radius = report['normalization']['raw_radius']
    with np.load(path, allow_pickle=False) as raw, np.load(package, allow_pickle=False) as data:
        if not np.allclose(raw['intrinsics'][:, :2] * (512/518), data['k'][:, :2]):
            raise ValueError('Camera mismatch')
        if not np.allclose(raw['views'][:, :, :3], data['views'][:, :, :3]):
            raise ValueError('Pose mismatch')
        out = []
        for mask, z, conf in zip(data['masks'], raw['depth'], raw['confidence']):
            z = cv2.resize(z.squeeze(), (512, 512)) / radius
            conf = cv2.resize(conf.squeeze(), (512, 512))
            interior = cv2.erode(mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
            valid = interior & np.isfinite(z) & (z > 0) & np.isfinite(conf)
            if not valid.any():
                raise ValueError('No foreground depth')
            valid &= conf >= np.percentile(conf[valid], 20)
            out.append(np.where(valid, z, 0).astype('f'))
        if len(out) != len(data['views']):
            raise ValueError('Missing depth view')
        return np.stack(out)


if __name__ == '__main__':
    root = Path('results/focal_trial')
    np.savez_compressed(root / 'depths.npz',
                        box=depth_prior(Path(sys.argv[1]), root / 'box.npz'),
                        flower=depth_prior(Path(sys.argv[2]), root / 'flower.npz'))
