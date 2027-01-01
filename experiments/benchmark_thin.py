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
from surface_trial import FORMAT
from texture_fit import refine_texture

TRIALS = {
    "finish": {
        "previous": {"motion": 0.05, "recall": 2.5, "detail": {"aligned": False}},
        "protected_legs": {"check": {}, "detail": {"aligned": False}},
        "protected_ridge": {"check": {}, "detail": {"aligned": False, "ridge": 2.5}},
        "restricted": {
            "check": {"motion": 0.08, "shift": 12, "rigidity": 3},
            "detail": {"aligned": False, "ridge": 3.5, "strength": 0.85},
        },
    },
    "plane": {
        "arch": {
            "spread": [0.04, 0.12, 0],
            "detail": {"aligned": False, "ridge": 2.5, "strength": 0.8},
        },
        "broad": {
            "spread": [0.075, 0.15, 0.01],
            "detail": {"aligned": False, "ridge": 3, "strength": 0.75},
        },
        "lifted": {
            "spread": [0.02, 0.14, 0.02],
            "detail": {"aligned": False, "ridge": 3.5, "strength": 0.85},
        },
        "paired": {
            "fit": [0.055, 2.5, 1, 2],
            "spread": [0.04, 0.12, 0.015],
            "detail": {"aligned": False, "ridge": 2, "strength": 0.85},
        },
    },
    "guarded": {
        "rigid": {
            "fit": [0.08, 2.5, 1, 0.5],
            "rigidity": 15,
            "detail": {"aligned": False, "steps": 6, "strength": 1.25},
        },
        "offset": {"fit": [0.08, 2, 1, 1], "shift": 12, "detail": {"aligned": False, "margin": 3}},
        "drift": {
            "fit": [0.1, 2.5, 2, 1.5],
            "shift": 20,
            "rigidity": 6,
            "detail": {"aligned": False, "margin": 3, "strength": 1.1},
        },
        "firm": {
            "fit": [0.105, 2, 1.5, 2],
            "shift": 8,
            "rigidity": 28,
            "detail": {"aligned": False, "steps": 9, "power": 1.5, "strength": 1.12},
        },
    },
    "focused": {
        "ridge": {"fit": [0.055, 2.5, 1, 2], "detail": {"aligned": False, "ridge": 2.5}},
        "ridge_fast": {
            "fit": [0.07, 2, 2, 2],
            "detail": {"aligned": False, "ridge": 3, "steps": 7, "strength": 1.15},
        },
        "ridge_wide": {
            "fit": [0.08, 1, 1.5, 4],
            "detail": {"aligned": False, "ridge": 3, "margin": 3},
        },
        "ridge_soft": {
            "fit": [0.09, 1.5, 2, 6],
            "detail": {"aligned": False, "ridge": 4, "margin": 3, "steps": 9},
        },
    },
    "recovery": {
        "narrow": {"fit": [0.07, 1.5, 3, 6], "ink": [0.55, 1.25]},
        "steady": {"fit": [0.085, 1.5, 8, 12], "ink": [0.8, 1.4]},
        "clearance": {"fit": [0.09, 1, 4, 22], "ink": [0.4, 1.0]},
        "wide": {"fit": [0.105, 1.5, 6, 18], "ink": [0.65, 1.05]},
    },
    "protected": {
        "retain": {"preserve": 6, "detail": {"aligned": False, "threshold": 0.06}},
        "soft_guide": {
            "preserve": 6,
            "guide": 5,
            "detail": {"aligned": False, "threshold": 0.1, "strength": 1.2},
        },
        "hard_guide": {
            "preserve": 12,
            "guide": 25,
            "detail": {"aligned": False, "threshold": 0.07, "dark": 1.5},
        },
        "transport_fit": {
            "preserve": 3,
            "guide": 70,
            "detail": {"aligned": False, "threshold": 0.05, "power": 5, "strength": 1.2},
        },
    },
    "transport": {
        "screen": {"transfer": [0.45, 0], "detail": {"aligned": False, "coherent": 0.65}},
        "layers": {
            "transfer": [0.45, 0.75],
            "detail": {"aligned": False, "coherent": 0.9, "strength": 1.2},
        },
        "separate": {"transfer": [0.85, 1.0], "detail": {"aligned": False, "power": 6}},
        "weak": {
            "transfer": [0.25, 1.0],
            "detail": {"aligned": False, "power": 1, "coherent": 0.5},
        },
    },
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
                if "check" in options:
                    from coverage_fit import protected_fit

                    model, report = protected_fit(model, inputs, views, **options["check"])
                    stats.update(report)
                if "fit" in options:
                    limit, recall, preserve, gap = options["fit"]
                    model["xyz"], report = deform(
                        model["xyz"],
                        inputs,
                        views,
                        limit=limit,
                        recall=recall,
                        preserve=preserve,
                        gap=gap,
                        shift=options.get("shift", 0),
                        rigidity=options.get("rigidity", 1),
                    )
                    stats.update(report)
                if "spread" in options:
                    from contact_plane import spread

                    model["xyz"], report = spread(model["xyz"], inputs, views, *options["spread"])
                    stats.update(report)
                if "ink" in options:
                    oriented, strength = options["ink"]
                    model = restore_texture(
                        model,
                        inputs,
                        views,
                        aligned=False,
                        oriented=oriented,
                        strength=strength,
                    )
                if "preserve" in options:
                    model["xyz"], report = deform(
                        model["xyz"],
                        inputs,
                        views,
                        limit=0.11,
                        recall=2.5,
                        preserve=options["preserve"],
                        guide=options.get("guide", 0),
                    )
                    stats.update(report)
                if "transfer" in options:
                    from foot_transport import transport

                    model["xyz"], report = transport(
                        model["xyz"], inputs, views, *options["transfer"]
                    )
                    stats.update(report)
                if "motion" in options:
                    model["xyz"], report = deform(
                        raw["xyz"],
                        inputs,
                        views,
                        limit=options["motion"],
                        recall=options.get("recall", 1.0),
                    )
                    stats.update(report)
                if "supports" in options:
                    model, report = lift(model, inputs, views, **options["supports"])
                    stats.update(report)
                    if report["supports"]:
                        refit, _ = refine_texture(model, inputs, views, "edge")
                        model[report["kept"] :] = refit[report["kept"] :]
                if "detail" in options:
                    model = restore_texture(
                        model,
                        inputs,
                        views,
                        native=options.get("native", False),
                        **options["detail"],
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
