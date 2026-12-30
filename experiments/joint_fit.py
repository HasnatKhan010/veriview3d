"""Refine a sparse DA3 capture in the existing world frame, then refit RGB."""

from joint_geometry import optimize
from surface_trial import fit
from texture_fit import project_inputs

STAGED = {"warmup": 36, "limit": 0.009, "width": 14, "photo": 0.35}
LOCKED = {**STAGED, "pivot": 1.0, "rotation_limit": 0.025, "translation_limit": 0.0}
PRESETS = {
    "split": {**LOCKED, "orbit": 0.020},
    "camera": {"mode": "camera"},
    "staged": STAGED,
    "stable": {**STAGED, "pivot": 0.65, "rotation_limit": 0.035},
}


def refine_capture(records, inputs, views, settings):
    updated = records.copy()
    settings = settings.copy()
    orbit = settings.pop("orbit", None)
    first = None
    if orbit is not None:
        # Use the original surface to estimate the rig. The second pass may
        # turn each camera about its recovered center but cannot move it.
        _, views, first = optimize(
            records["xyz"], views, inputs["prior"], inputs["rgb"], inputs["masks"],
            mode="camera", rotation_limit=orbit, photo=settings["photo"],
        )
    points, cameras, stats = optimize(
        records["xyz"],
        views,
        inputs["prior"],
        inputs["rgb"],
        inputs["masks"],
        **settings,
    )
    if first is not None:
        stats["orbit"] = first
    updated["xyz"] = points
    images, masks, maps = project_inputs(updated, inputs, cameras)
    support = fit(updated, maps, images, masks, smooth=True)
    return updated, cameras, support, stats
