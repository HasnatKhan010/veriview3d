"""Render the four-view VGGT point cloud into unseen synthetic Lego cameras.

This is a deliberately simple colored-point baseline. It uses GT input camera
centers for Sim(3) alignment to the evaluation frame; that oracle alignment
cannot be used for a real phone capture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.evaluation import evaluate_directory, json_safe_metrics  # noqa: E402


HELDOUT_IDS = (10, 20, 30, 40, 50, 60, 70, 80)


def load_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        if stream.readline().strip() != "ply" or stream.readline().strip() != "format ascii 1.0":
            raise ValueError("Expected ASCII PLY")
        properties = []
        count = None
        in_vertices = False
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                in_vertices = parts[1] == "vertex"
                if in_vertices:
                    count = int(parts[2])
            elif parts[0] == "property" and in_vertices:
                properties.append(parts[-1])
            elif parts[0] == "end_header":
                break
        if count is None or count <= 0:
            raise ValueError("PLY vertex count is missing")
        required = ["x", "y", "z", "red", "green", "blue"]
        if any(name not in properties for name in required):
            raise ValueError("PLY requires XYZ and RGB vertex properties")
        raw = np.loadtxt(stream, max_rows=count, dtype=np.float64, ndmin=2)
    if raw.shape != (count, len(properties)) or not np.isfinite(raw).all():
        raise ValueError("PLY vertex data is incomplete or nonfinite")
    xyz = raw[:, [properties.index(name) for name in ("x", "y", "z")]]
    rgb = np.clip(raw[:, [properties.index(name) for name in ("red", "green", "blue")]], 0, 255)
    return xyz, rgb.astype(np.uint8)


def render_points(
    xyz: np.ndarray, rgb: np.ndarray, camera_to_world: np.ndarray, focal: float,
    size: int, point_radius: int,
) -> np.ndarray:
    camera = (xyz - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    depth = -camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    x = np.rint(focal * camera[:, 0] / safe + size / 2).astype(np.int32)
    y = np.rint(-focal * camera[:, 1] / safe + size / 2).astype(np.int32)
    visible = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    order = np.flatnonzero(visible)[np.argsort(depth[visible])[::-1]]
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for index in order:
        color = tuple(int(channel) for channel in rgb[index, ::-1]) + (255,)
        cv2.circle(rgba, (int(x[index]), int(y[index])), point_radius, color, -1)
    return rgba


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-radius", type=int, default=3)
    args = parser.parse_args()
    if not (1 <= args.point_radius <= 20):
        parser.error("point radius must be between 1 and 20 pixels")

    trial = ROOT / "results" / "lego_object_trial_v2"
    data = ROOT / "data" / "nerf_lego"
    output = ROOT / "results" / "point_splat_baseline"
    output.mkdir(parents=True, exist_ok=True)
    xyz, rgb = load_ascii_ply(trial / "lego_four_view_points.ply")
    estimates = json.loads((trial / "camera_estimates.json").read_text(encoding="utf-8"))
    alignment = estimates["alignment_predicted_to_gt"]
    scale = float(alignment["scale"])
    rotation = np.asarray(alignment["row_vector_rotation"])
    pred_mean = np.asarray(alignment["predicted_camera_mean"])
    gt_mean = np.asarray(alignment["gt_camera_mean"])
    aligned_xyz = scale * (xyz - pred_mean) @ rotation + gt_mean

    metadata = json.loads((data / "transforms_train.json").read_text(encoding="utf-8"))
    by_id = {
        int(Path(frame["file_path"]).name.split("_")[-1]): np.asarray(frame["transform_matrix"])
        for frame in metadata["frames"]
    }
    size = 800
    focal = size / (2 * np.tan(metadata["camera_angle_x"] / 2))
    for frame_id in HELDOUT_IDS:
        rendered = render_points(
            aligned_xyz, rgb, by_id[frame_id], focal, size, args.point_radius
        )
        if not cv2.imwrite(str(output / f"r_{frame_id}.png"), rendered):
            raise RuntimeError(f"Failed to save frame {frame_id}")

    # Evaluate against the exact reserved images only, not the four input views.
    references = data / "heldout"
    references.mkdir(exist_ok=True)
    for frame_id in HELDOUT_IDS:
        source = data / "train" / f"r_{frame_id}.png"
        destination = references / source.name
        if not destination.exists():
            destination.write_bytes(source.read_bytes())
    metrics = json_safe_metrics(evaluate_directory(references, output))
    report = {
        "method": "fixed-radius colored point splatting of VGGT four-view point cloud",
        "point_count": int(len(xyz)),
        "point_radius_px": args.point_radius,
        "alignment": "Sim(3) from four ground-truth input camera centers",
        "heldout_ids": list(HELDOUT_IDS),
        "background": "white alpha composite",
        "metrics": metrics,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
