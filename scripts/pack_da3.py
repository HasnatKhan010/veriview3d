"""Pack uncropped photos and reviewed binary masks for a single DA3 run."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from prepare_focal_trial import letterbox_mask, load_image, long_edge_intrinsics
from prepare_native import native


def pack(folder, output, equivalent_mm=None):
    photos = sorted(
        p for p in (folder / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(photos) not in (4, 5) or len({p.stem.casefold() for p in photos}) != len(photos):
        raise ValueError("Supply four or five images with unique names")
    rgb, masks, prior, original = [], [], [], []
    focals = set()
    for path in photos:
        frame, size, tag = load_image(path)
        focal = tag if equivalent_mm is None else equivalent_mm
        if not focal:
            raise ValueError("Missing EXIF focal length. Specify --equivalent-mm")
        focals.add(focal)
        if len(focals) != 1:
            raise ValueError("Mixed focal lengths. Use the same lens and zoom")
        mask_path = folder / "masks" / (path.stem + ".png")
        with Image.open(mask_path) as source:
            if (
                source.mode not in ("1", "L", "P")
                or len(np.unique(source)) != 2
                or source.getextrema()[0] != 0
            ):
                raise ValueError(f"Expected a binary mask with black background for {path.name}")
        mask = letterbox_mask(mask_path, size)
        if not mask.any():
            raise ValueError("Mask too small to sample")
        masks.append(mask)
        prior.append(long_edge_intrinsics(*size, focal))
        rgb.append(frame)
        with Image.open(path) as im:
            original.append(native(im))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, rgb=rgb, masks=masks, prior=prior, original=original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--equivalent-mm", type=float, help="35 mm equivalent for all frames")
    args = parser.parse_args()
    pack(args.folder, args.output, args.equivalent_mm)
