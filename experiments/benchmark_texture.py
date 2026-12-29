"""Ablate alignment and regularization with frozen cameras and geometry."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
from focal_trial import render
from surface_trial import FORMAT
from texture_fit import observations, project_inputs, recolor, selective_fit


def benchmark(high=False, guided=False):
    cv2.setNumThreads(2)
    info = {
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
    }
    print(info, flush=True)
    label = "texture_high" if high else "texture"
    if guided:
        if high:
            raise ValueError("Guided trial requires the base resolution")
        label = "texture_guided"
    with ZipFile(label + ".zip", "w", compression=ZIP_DEFLATED) as archive:
        for case in ("box", "flower", "rhino"):
            records = np.fromfile(case + ".splat", dtype=FORMAT)
            views = json.loads(Path(case + ".json").read_text())["views"]
            original = None
            if high:
                with np.load("native.npz") as data:
                    original = data[case]
            with np.load(case + ".npz") as inputs:
                images, masks, maps = project_inputs(records, inputs, views, original)
            aligned, shifts = observations(records, maps, images, masks)
            info[case] = {"points": len(records), "alignment": shifts}
            print(case, shifts, flush=True)
            variants = [
                ("baseline", None, 1.0),
                ("aligned", aligned, 1.0),
                ("detail", images, 0.45),
                ("both", aligned, 0.45),
            ]
            if high:
                variants = [
                    ("native", images, 1.0),
                    ("native_aligned", aligned, 1.0),
                    ("native_detail", images, 0.45),
                    ("native_both", aligned, 0.45),
                ]
            if guided:
                variants = [("guided", aligned, None), ("selective", aligned, None)]
            for method, source, strength in variants:
                if guided:
                    model = selective_fit(
                        records, maps, aligned, masks, selective=method == "selective"
                    )
                else:
                    model = (
                        records
                        if source is None
                        else recolor(records, maps, source, masks, strength)
                    )
                for field in ("xyz", "q", "scale"):
                    np.testing.assert_array_equal(model[field], records[field])
                np.testing.assert_array_equal(model["rgba"][:, 3], records["rgba"][:, 3])
                if source is not None:
                    model.tofile(f"{case}_{method}.splat")
                render(model, case, method, archive)
                print(case, method, flush=True)
            del maps
        archive.writestr(label + ".json", json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    import sys

    benchmark("--high" in sys.argv, "--guided" in sys.argv)
