"""Compare joint fitting with camera and surface controls on the same evaluation rig."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
from focal_trial import render
from joint_fit import PRESETS, refine_capture
from surface_trial import FORMAT
from texture_fit import EDGE_SIGMA, refine_texture


def run_case(raw, views, inputs, settings):
    model, metrics, texture = raw.copy(), {}, "guided"
    if settings is not None:
        options = settings.copy()
        if "edge_sigma" in options:
            if options.pop("edge_sigma") != EDGE_SIGMA:
                raise ValueError("Unsupported edge scale")
            texture = "edge"
        model, views, _, metrics = refine_capture(raw, inputs, views, options)
    model, _ = refine_texture(model, inputs, views, texture)
    metrics["views"] = views.tolist()
    return model, metrics


MODERATE = {**PRESETS["staged"], "rotation_limit": 0.020}

TRIALS = {
    "stability": {
        "original_guided": None,
        "original_staged": PRESETS["staged"],
        "stable": PRESETS["stable"],
        "stable_edge": {**PRESETS["stable"], "edge_sigma": EDGE_SIGMA},
    },
    "hybrid": {
        "near": {**PRESETS["staged"], "pivot": 0.35, "rotation_limit": 0.035},
        "middle": PRESETS["stable"],
        "far": {**PRESETS["staged"], "pivot": 0.85, "rotation_limit": 0.035},
    },
    "affinity": {
        "edge": {**MODERATE, "edge_sigma": EDGE_SIGMA},
        "agreement": {**MODERATE, "photo": 0.8},
        "combined": {**MODERATE, "photo": 0.8, "edge_sigma": EDGE_SIGMA},
    },
    "anchor": {
        "pivot": {**PRESETS["staged"], "pivot": 1.0, "rotation_limit": 0.020},
        "pivot_small": {**PRESETS["staged"], "pivot": 1.0, "rotation_limit": 0.009},
        "pivot_large": {**PRESETS["staged"], "pivot": 1.0, "rotation_limit": 0.035},
    },
    "rotation": {
        "fixed": {**PRESETS["staged"], "rotation_limit": 0.0},
        "tight": {**PRESETS["staged"], "rotation_limit": 0.009},
        "moderate": MODERATE,
    },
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
