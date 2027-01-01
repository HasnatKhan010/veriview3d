"""Experimental single-capture reconstruction. No evaluation data required."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from da3_surface import reconstruct
from infer_da3 import infer, load_model
from multiview_geometry import normalize


def run(
    capture,
    output,
    mode,
    strict=False,
    texture="baseline",
    refinement="none",
    gap_padding=None,
    thin_parts=False,
    protect_legs=False,
):
    if thin_parts and protect_legs:
        raise ValueError("Choose one thin-part fit")
    if gap_padding is not None and (strict or gap_padding not in (2, 4)):
        raise ValueError("Gap padding is only valid with tolerant surface recovery")
    with np.load(capture, allow_pickle=False) as package:
        inputs = {key: package[key] for key in ("rgb", "masks", "prior")}
        frames = package["original"] if mode == "original" else inputs["rgb"]
    n = len(frames)
    if (
        n not in (4, 5)
        or inputs["rgb"].shape != (n, 512, 512, 3)
        or inputs["rgb"].dtype != np.uint8
        or inputs["masks"].dtype != bool
        or inputs["masks"].shape != (n, 512, 512)
    ):
        raise ValueError("Expected four or five aligned RGB frames and boolean masks")
    torch.manual_seed(21)
    model = load_model()
    size = 756 if mode in ("large", "original") else 518
    result = infer(model, frames, size, ray=mode == "rays")
    del model
    torch.cuda.empty_cache()
    views, depth, bounds = normalize(
        result["views"], inputs["prior"], result["depth"], result["confidence"], inputs["masks"]
    )
    records, support = reconstruct(
        inputs,
        {"views": views, "depth": depth, "bounds": bounds},
        tolerance=0.0 if strict else 12.0,
        gap_radius=24 if gap_padding is not None else 0,
        gap_padding=gap_padding if gap_padding is not None else 2,
    )
    diagnostics = {}
    if refinement != "none":
        from joint_fit import PRESETS, refine_capture

        records, views, support, diagnostics = refine_capture(
            records, inputs, views, PRESETS[refinement]
        )
    registration = []
    if texture != "baseline":
        from texture_fit import refine_texture

        base_texture = "edge" if texture in ("strokes", "ridge") else texture
        records, registration = refine_texture(records, inputs, views, base_texture)
    if thin_parts:
        from branch_fit import deform

        records["xyz"], thin_stats = deform(records["xyz"], inputs, views, limit=0.05, recall=2.5)
        diagnostics["thin_parts"] = thin_stats
    if protect_legs:
        from coverage_fit import protected_fit

        records, diagnostics["protected_legs"] = protected_fit(records, inputs, views)
    if texture in ("strokes", "ridge"):
        from stroke_fit import restore_texture

        records = restore_texture(
            records, inputs, views, aligned=False, ridge=2.5 if texture == "ridge" else 0.0
        )
    if (
        not len(records)
        or not np.isfinite(records["xyz"]).all()
        or not np.isfinite(records["scale"]).all()
        or np.any(records["scale"] <= 0)
    ):
        raise ValueError("Invalid surface")
    summary = {
        "mode": mode,
        "refinement": refinement,
        "geometry_fit": diagnostics,
        "texture": texture,
        "registration": registration,
        "strict": strict,
        "gap_padding": gap_padding,
        "gpu": torch.cuda.get_device_name(),
        "points": len(records),
        "supported": support,
        "views": views.tolist(),
        "intrinsics": inputs["prior"].tolist(),
    }
    metadata = json.dumps(summary, indent=2, allow_nan=False)
    output.parent.mkdir(exist_ok=True, parents=True)
    records.tofile(output)
    output.with_suffix(".json").write_text(metadata + "\n")
    print(output, len(records), "splats, color support", round(support, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode", choices=["decoder", "rays", "large", "original"], default="original"
    )
    parser.add_argument("--strict", action="store_true", help="Require every view to agree")
    parser.add_argument(
        "--refinement",
        choices=["none", "camera", "staged", "stable", "split"],
        default="none",
        help="Use split to fit centers first and lock them during orientation refinement",
    )
    parser.add_argument(
        "--texture",
        choices=["baseline", "aligned", "guided", "both", "edge", "strokes", "ridge"],
        default="baseline",
        help="Optional texture refit after surface recovery",
    )
    parser.add_argument(
        "--gap-padding",
        choices=(2, 4),
        type=int,
        help="Protect visible gaps while tolerating this many pixels of boundary uncertainty",
    )
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument(
        "--protect-legs",
        action="store_true",
        help="Try a local leg fit and reject it if input foreground coverage falls in any view.",
    )
    shape.add_argument(
        "--thin-parts",
        action="store_true",
        help="Experimental local shape fit near thin mask protrusions. Check all sides for stretching.",
    )
    args = parser.parse_args()
    if args.gap_padding is not None and args.strict:
        parser.error("--gap-padding modifies tolerant recovery and cannot be used with --strict")
    if args.output.suffix != ".splat":
        parser.error("Output must end in .splat")
    run(
        args.capture,
        args.output,
        args.mode,
        args.strict,
        args.texture,
        args.refinement,
        args.gap_padding,
        args.thin_parts,
        args.protect_legs,
    )
