"""Export Gaussian centers as a viewer-compatible colored-point diagnostic.

This discards Gaussian scale, orientation and opacity blending. It is not a
Gaussian asset or a mesh, and its appearance must not be used for render scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-opacity", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 <= args.min_opacity < 1:
        parser.error("--min-opacity must be in [0, 1)")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    required = ("means", "color_logits", "opacity_logits")
    if any(name not in checkpoint for name in required):
        raise ValueError(f"Checkpoint needs {required}")
    means = checkpoint["means"].detach().float().numpy()
    colors = torch.sigmoid(checkpoint["color_logits"].detach().float()).numpy()
    opacities = torch.sigmoid(checkpoint["opacity_logits"].detach().float()).numpy()
    if (means.ndim != 2 or means.shape[1] != 3 or colors.shape != means.shape
            or opacities.shape != (len(means),) or not np.isfinite(means).all()
            or not np.isfinite(colors).all() or not np.isfinite(opacities).all()):
        raise ValueError("Malformed or nonfinite Gaussian checkpoint tensors")
    keep = opacities >= args.min_opacity
    xyz = means[keep]
    rgb = np.rint(np.clip(colors[keep], 0, 1) * 255).astype(np.uint8)
    if len(xyz) == 0:
        raise ValueError("Opacity threshold excluded every Gaussian")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for point, color in zip(xyz, rgb):
            stream.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {color[0]} {color[1]} {color[2]}\n")
    report = {
        "checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "source_gaussians": int(len(means)),
        "exported_centers": int(len(xyz)),
        "min_opacity": args.min_opacity,
        "caveat": "XYZ/RGB center diagnostic; Gaussian scales, rotations and blending removed; not an image or mesh quality result",
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
