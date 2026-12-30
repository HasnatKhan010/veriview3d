"""Compare joint fitting with camera and surface controls on the same evaluation rig."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
from focal_trial import render
from joint_fit import PRESETS
from joint_geometry import optimize
from surface_trial import FORMAT
from texture_fit import observations, project_inputs, recolor, selective_fit


def run_case(raw, views, inputs, settings):
    model = raw.copy()
    metrics = {}
    if settings is not None:
        xyz, views, metrics = optimize(
            raw["xyz"], views, inputs["prior"], inputs["rgb"], inputs["masks"], **settings
        )
        model["xyz"] = xyz
    images, masks, maps = project_inputs(model, inputs, views)
    if settings is not None:
        model = recolor(model, maps, images, masks)
    aligned, _ = observations(model, maps, images, masks)
    model = selective_fit(model, maps, aligned, masks, selective=False)
    metrics["views"] = views.tolist()
    return model, metrics


TRIALS = {
    "joint": {
        "guided": None,
        "camera": PRESETS["camera"],
        "shape": {"mode": "shape"},
        "joint": {},
        "photo": {"photo": 0.35},
    },
    "bounded": {
        "small": {"steps": 36, "limit": 0.016, "pose_scale": 0.38, "photo": 0.35},
        "rigid": {"steps": 52, "limit": 0.027, "pose_scale": 0.22, "photo": 0.35},
        "local": {"steps": 48, "width": 16, "limit": 0.035, "pose_scale": 0.34, "photo": 0.55},
    },
    "staged": {
        "warm": {"warmup": 36, "limit": 0.009, "width": 14},
        "balanced": PRESETS["staged"],
        "contour": {"warmup": 40, "limit": 0.019, "width": 14, "photo": 0.35},
    },
}


def benchmark(label="joint"):
    cv2.setNumThreads(2)
    variants = TRIALS[label]
    info = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "variants": variants,
    }
    print(info, flush=True)
    with ZipFile(label + ".zip", "w", compression=ZIP_DEFLATED) as archive:
        for case in ("box", "flower", "rhino"):
            raw = np.fromfile(case + ".splat", dtype=FORMAT)
            views = np.asarray(json.loads(Path(case + ".json").read_text())["views"])
            info[case] = {}
            with np.load(case + ".npz") as inputs:
                for name, settings in variants.items():
                    result, stats = run_case(raw, views, inputs, settings)
                    info[case][name] = stats
                    result.tofile(f"{case}_{name}.splat")
                    print(case, name, stats.get("trace"), stats.get("mean_motion"), flush=True)
                    render(result, case, name, archive)
        archive.writestr(label + ".json", json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS, default="joint", nargs="?")
    benchmark(parser.parse_args().trial)
