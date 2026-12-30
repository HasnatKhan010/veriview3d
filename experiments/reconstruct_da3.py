"""Experimental single-capture reconstruction. No evaluation data required."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from da3_surface import reconstruct
from infer_da3 import infer, load_model
from multiview_geometry import normalize


def run(capture, output, mode, strict=False, texture="baseline", refinement="none"):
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

        records, registration = refine_texture(records, inputs, views, texture)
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
        choices=["none", "camera", "staged", "stable"],
        default="none",
        help="Camera, staged, or pivot-constrained staged refinement",
    )
    parser.add_argument(
        "--texture",
        choices=["baseline", "aligned", "guided", "both", "edge"],
        default="baseline",
        help="Optional texture refit after surface recovery",
    )
    args = parser.parse_args()
    if args.output.suffix != ".splat":
        parser.error("Output must end in .splat")
    run(args.capture, args.output, args.mode, args.strict, args.texture, args.refinement)
