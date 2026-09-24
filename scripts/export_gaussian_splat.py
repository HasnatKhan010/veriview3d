"""Export a gsplat checkpoint to antimatter15's 32-byte .splat format.

Records contain XYZ float32, scale float32, RGBA uint8, and normalized WXYZ
quaternion uint8. This is an appearance asset, not a polygon mesh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

SPLAT_DTYPE = np.dtype([
    ("xyz", "<f4", (3,)),
    ("scale", "<f4", (3,)),
    ("rgba", "u1", (4,)),
    ("rotation_wxyz", "u1", (4,)),
])
assert SPLAT_DTYPE.itemsize == 32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-opacity", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.min_opacity < 1:
        parser.error("--min-opacity must be in [0, 1)")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    required = ("means", "quats", "log_scales", "opacity_logits", "color_logits")
    if any(name not in checkpoint for name in required):
        raise ValueError(f"Checkpoint needs {required}")
    means = checkpoint["means"].detach().float().numpy()
    quats = checkpoint["quats"].detach().float().numpy()
    log_scales = checkpoint["log_scales"].detach().float().numpy()
    opacity = torch.sigmoid(checkpoint["opacity_logits"].detach().float()).numpy()
    color = torch.sigmoid(checkpoint["color_logits"].detach().float()).numpy()
    count = len(means)
    if (means.shape != (count, 3) or quats.shape != (count, 4) or log_scales.shape != (count, 3)
            or opacity.shape != (count,) or color.shape != (count, 3)
            or not all(np.isfinite(value).all() for value in (means, quats, log_scales, opacity, color))):
        raise ValueError("Malformed or nonfinite Gaussian checkpoint tensors")
    scales = np.exp(log_scales)
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    if not np.isfinite(scales).all() or np.any(scales <= 0) or np.any(norm < 1e-8):
        raise ValueError("Invalid Gaussian scales or rotations")
    rotation = quats / norm
    keep = opacity >= args.min_opacity
    if not keep.any():
        raise ValueError("Opacity threshold excluded every Gaussian")
    # Match the reference converter's size/opacity ordering for progressive load.
    selected = np.flatnonzero(keep)
    priority = np.prod(scales[selected], axis=1) * opacity[selected]
    indices = selected[np.argsort(priority)[::-1]]
    records = np.empty(len(indices), dtype=SPLAT_DTYPE)
    records["xyz"] = means[indices]
    records["scale"] = scales[indices]
    rgba = np.column_stack((color[indices], opacity[indices]))
    records["rgba"] = np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    records["rotation_wxyz"] = np.clip(rotation[indices] * 128 + 128, 0, 255).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records.tofile(args.output)

    decoded = np.fromfile(args.output, dtype=SPLAT_DTYPE)
    if len(decoded) != len(indices) or not np.array_equal(decoded["xyz"], records["xyz"]):
        raise RuntimeError("Splat binary round-trip failed")
    report = {
        "format": "antimatter15 .splat, 32 bytes per Gaussian, WXYZ quaternion",
        "source_gaussians": count,
        "exported_gaussians": int(len(indices)),
        "bytes": args.output.stat().st_size,
        "min_opacity": args.min_opacity,
        "source_checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "caveat": "Gaussian appearance asset; not a polygon mesh or proof of accurate hidden geometry",
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
