"""Render fixed-pose thin-part and texture controls. Reference images stay local."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch
from branch_fit import deform
from focal_trial import render
from stroke_fit import restore_texture
from support_lift import lift
from texture_fit import refine_texture
from surface_trial import FORMAT

TRIALS = {
    "balance": {
        "balanced_05": {"motion": 0.05, "recall": 2.5, "detail": {"aligned": False}},
        "balanced_09": {"motion": 0.09, "recall": 2.5, "detail": {"aligned": False}},
        "balanced_14": {"motion": 0.14, "recall": 2.5, "detail": {"aligned": False}},
    },
    "stance": {
        "square_fit": {"supports": {"width": 0.75, "attach": True, "stance": 1.0}},
        "compact": {"supports": {"width": 0.75, "attach": True, "stance": 0.85}},
        "fit_compact": {"supports": {"width": 0.8, "attach": True, "budget": 0.10, "stance": 0.85}},
    },
    "contact": {
        "connected": {"supports": {"width": 0.8, "attach": True}},
        "tilt": {"supports": {"width": 0.8, "attach": True, "budget": 0.12}},
        "adjust": {"supports": {"width": 0.65, "attach": True, "budget": 0.20}},
    },
    "supports": {
        "round": {"supports": {"width": 1.0}},
        "slim": {"supports": {"width": 0.65}},
        "joined": {"supports": {"width": 0.85, "cut": -4.0}},
    },
    "frequency": {
        "light": {"detail": {"aligned": False, "strength": 0.55}},
        "native_light": {"native": True, "detail": {"aligned": False, "strength": 0.55}},
        "native_full": {"native": True, "detail": {"aligned": False}},
    },
    "limbs": {
        "local_04": {"motion": 0.04},
        "local_08": {"motion": 0.08},
        "local_14": {"motion": 0.14},
    },
    "strokes": {
        "source_fit": {},
        "all_views": {"detail": {"dominant": False}},
        "dominant": {"detail": {}},
        "unaligned": {"detail": {"aligned": False}},
    },
}


def benchmark(label):
    cv2.setNumThreads(2)
    variants = TRIALS[label]
    info = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "variants": variants,
    }
    with ZipFile(label + ".zip", "w", compression=ZIP_DEFLATED) as archive:
        for case in ("box", "flower", "rhino"):
            raw = np.fromfile(case + ".splat", dtype=FORMAT)
            views = np.asarray(json.loads(Path(case + ".json").read_text())["views"])
            info[case] = {}
            with np.load(case + ".npz") as data:
                inputs = dict(data)
            if any(v.get("native") for v in variants.values()):
                with np.load("native.npz") as frames:
                    inputs["original"] = frames[case]
            for name, options in variants.items():
                model = raw.copy()
                stats = {"views": views.tolist()}
                if "motion" in options:
                    model["xyz"], report = deform(
                        raw["xyz"], inputs, views, limit=options["motion"],
                        recall=options.get("recall", 1.0),
                    )
                    stats.update(report)
                if "supports" in options:
                    model, report = lift(model, inputs, views, **options["supports"])
                    stats.update(report)
                    if report["supports"]:
                        refit, _ = refine_texture(model, inputs, views, "edge")
                        model[report["kept"]:] = refit[report["kept"]:]
                if "detail" in options:
                    model = restore_texture(
                        model, inputs, views, native=options.get("native", False), **options["detail"]
                    )
                stats["points"] = len(model)
                model.tofile(f"{case}_{name}.splat")
                info[case][name] = stats
                print(case, name, len(model), flush=True)
                render(model, case, name, archive)
        archive.writestr(label + ".json", json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    benchmark(parser.parse_args().trial)
