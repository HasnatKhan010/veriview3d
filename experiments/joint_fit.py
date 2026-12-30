"""Refine a sparse DA3 capture in the existing world frame, then refit RGB."""

from joint_geometry import optimize
from surface_trial import fit
from texture_fit import project_inputs

STAGED = {"warmup": 36, "limit": 0.009, "width": 14, "photo": 0.35}
PRESETS = {
    "camera": {"mode": "camera"},
    "staged": STAGED,
    "stable": {**STAGED, "pivot": 0.65, "rotation_limit": 0.035},
}


def refine_capture(records, inputs, views, settings):
    updated = records.copy()
    points, cameras, stats = optimize(
        records["xyz"],
        views,
        inputs["prior"],
        inputs["rgb"],
        inputs["masks"],
        **settings,
    )
    updated["xyz"] = points
    images, masks, maps = project_inputs(updated, inputs, cameras)
    support = fit(updated, maps, images, masks, smooth=True)
    return updated, cameras, support, stats
