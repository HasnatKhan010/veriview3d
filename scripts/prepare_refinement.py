"""Prepare an opt-in, uncropped, same-lens refinement from a verified capture."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

from pack_depth_prior import depth_prior
from pack_surface_trial import pack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from veriview3d.focal_prior import long_edge_intrinsics


def prepare(folder, target, equivalent_mm):
    if target.suffix != '.npz':
        raise ValueError('Output must end in .npz')
    with tempfile.TemporaryDirectory() as temp:
        package = Path(temp) / 'capture.npz'
        pack(folder, package)
        depth = depth_prior(folder, package)
        with np.load(package, allow_pickle=False) as data:
            priors = []
            for idx in range(1, len(data['views']) + 1):
                with Image.open(folder / f'photo_{idx}_mask.png') as mask:
                    priors.append(long_edge_intrinsics(*mask.size, equivalent_mm))
            payload = {key: data[key] for key in ('rgb', 'views', 'bounds', 'masks')}
            with target.open('xb') as stream:
                np.savez_compressed(stream, **payload, prior=priors, depth=depth)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--equivalent-mm', type=float, required=True,
                        help='35mm-equivalent EXIF value common to all original frames')
    args = parser.parse_args()
    prepare(args.folder, args.target, args.equivalent_mm)
