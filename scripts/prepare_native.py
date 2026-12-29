"""Resample original input photographs once for native-resolution inference."""

import json

import numpy as np
from PIL import Image, ImageOps
from prepare_focal_trial import CASES, ROOT
from prepare_multiview import OUT


def native(im, side=756):
    image = ImageOps.exif_transpose(im).convert("RGB")
    shape = tuple(round(s * side / max(image.size)) for s in image.size)
    result = Image.new("RGB", (side, side), (127, 127, 127))
    result.paste(
        image.resize(shape, Image.Resampling.LANCZOS), tuple((side - s) // 2 for s in shape)
    )
    return np.asarray(result)


if __name__ == "__main__":
    frames = {}
    for case, split in json.loads((OUT / "split.json").read_text()).items():
        source = ROOT / "data/navi_rhino/multiview-08-pixel_4xl"
        if case in CASES:
            spec, dataset = CASES[case]
            info = json.loads((ROOT / "benchmarks" / (spec + ".json")).read_text())
            source = (
                ROOT / "data" / dataset / info.get("object_id", info.get("object")) / info["scene"]
            )
        batch = []
        with np.load(OUT / (case + ".npz")) as package:
            for i, idx in enumerate(split["inputs"]):
                with Image.open(source / f"images/{idx:03}.jpg") as im:
                    if not np.array_equal(native(im, 512), package["rgb"][i]):
                        raise ValueError("Frame identity mismatch")
                    batch.append(native(im))
        frames[case] = batch
    np.savez_compressed(OUT / "native.npz", **frames)
