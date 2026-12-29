"""Prepare input-only DA3 comparison packages. Evaluation photos remain local."""

import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
from prepare_focal_trial import ROOT, letterbox_mask, load_image, long_edge_intrinsics

OUT = ROOT / "results/multiview"


def rhino():
    split = json.loads((ROOT / "benchmarks/navi_rhino_v1.json").read_text())
    source = ROOT / "data/navi_rhino" / split["scene"]
    ids, reserved = split["input_ids"], split["heldout_ids"]
    if len(ids) != 4 or len(reserved) != 8 or len(set(ids + reserved)) != 12:
        raise ValueError("Bad rhino split")
    images, masks, intrinsics = [], [], []
    refs = OUT / "rhino/refs"
    refs.mkdir(parents=True, exist_ok=True)
    for idx in ids + reserved:
        image, size, tag = load_image(source / f"images/{idx:03}.jpg")
        mask = letterbox_mask(source / f"masks/{idx:03}.png", size)
        if idx in ids:
            images.append(image)
            masks.append(mask)
            intrinsics.append(long_edge_intrinsics(*size, tag))
        else:
            Image.fromarray(np.dstack((image, mask.astype("uint8") * 255))).save(
                refs / f"r_{idx:03}.png"
            )
    np.savez_compressed(OUT / "rhino.npz", rgb=images, masks=masks, prior=intrinsics)
    return {"inputs": ids, "reserved": reserved}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {"rhino": rhino()}
    for case in ("box", "flower"):
        original = ROOT / "results/focal_trial"
        entry = json.loads((original / "diagnosis.json").read_text())[case]
        cases[case] = {k: entry[k] for k in ("inputs", "reserved")}
        with np.load(original / (case + ".npz")) as data:
            np.savez_compressed(
                OUT / (case + ".npz"), **{k: data[k] for k in ("rgb", "masks", "prior")}
            )
    with ZipFile(OUT / "inputs.zip", "w") as archive:
        for case in cases:
            archive.write(OUT / (case + ".npz"), case + ".npz")
    (OUT / "split.json").write_text(json.dumps(cases, indent=2) + "\n")
