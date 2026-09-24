"""Annotate the local VGGT Lego point cloud with four-view photo support.

This diagnostic uses VGGT cameras and the same four input photos, without
ground-truth alignment. It labels support on predicted points, not accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.evidence import point_view_support  # noqa: E402
from scripts.evaluate_point_splat import load_ascii_ply  # noqa: E402


def main() -> None:
    trial = ROOT / "results" / "lego_object_trial_v2"
    data = ROOT / "data" / "nerf_lego" / "train"
    output = ROOT / "results" / "evidence_map"
    output.mkdir(parents=True, exist_ok=True)
    xyz, rgb = load_ascii_ply(trial / "lego_four_view_points.ply")
    estimates = json.loads((trial / "camera_estimates.json").read_text(encoding="utf-8"))
    input_ids = estimates["input_ids"]
    cameras = np.asarray(estimates["predicted_world_to_camera_opencv"], dtype=np.float64)
    ks = np.asarray(estimates["predicted_intrinsics_518px"], dtype=np.float64)
    masks = []
    for frame_id in input_ids:
        image = cv2.imread(str(data / f"r_{frame_id}.png"), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"Missing RGBA benchmark input: r_{frame_id}.png")
        alpha = cv2.resize(image[:, :, 3], (518, 518), interpolation=cv2.INTER_AREA)
        masks.append(alpha > 127)
    visible = point_view_support(xyz, cameras, ks, masks)
    counts = visible.sum(axis=1).astype(np.uint8)
    path = output / "lego_photo_support.ply"
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property uchar support_count\nend_header\n"
        )
        for point, color, count in zip(xyz, rgb, counts, strict=True):
            stream.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{color[0]} {color[1]} {color[2]} {count}\n"
            )
    histogram = np.bincount(counts, minlength=len(input_ids) + 1)
    report = {
        "purpose": "photo support on VGGT-predicted sampled points",
        "input_ids": input_ids,
        "point_count": len(xyz),
        "support_histogram": {str(n): int(value) for n, value in enumerate(histogram)},
        "any_view_fraction": round(float(np.mean(counts >= 1)), 5),
        "two_or_more_fraction": round(float(np.mean(counts >= 2)), 5),
        "caveat": "This is visibility on a predicted point cloud using predicted cameras and masks. It is not surface accuracy, uncertainty, or whole-object coverage.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
