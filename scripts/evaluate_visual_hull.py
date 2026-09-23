"""Controlled four-view Lego silhouette baseline using known synthetic cameras.

This is an oracle-camera geometry baseline, not the phone-photo reconstruction
pipeline. It tests whether four silhouettes constrain the visible shape at all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_IDS = (0, 89, 32, 17)
HELDOUT_IDS = (10, 20, 30, 40, 50, 60, 70, 80)


def load_mask(path: Path) -> np.ndarray:
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected an RGBA PNG: {path}")
    return rgba[:, :, 3] > 127


def project(points: np.ndarray, camera_to_world: np.ndarray, focal: float, size: int):
    """Project NeRF/OpenGL world points into image pixels (y axis points down)."""
    rotation = camera_to_world[:3, :3]
    translation = camera_to_world[:3, 3]
    camera = (points - translation) @ rotation
    depth = -camera[:, 2]
    safe_depth = np.maximum(depth, 1e-6)
    x = np.rint(focal * camera[:, 0] / safe_depth + size / 2).astype(np.int32)
    y = np.rint(-focal * camera[:, 1] / safe_depth + size / 2).astype(np.int32)
    valid = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def project_opencv(points: np.ndarray, world_to_camera: np.ndarray, k: np.ndarray, size: int):
    """Project points through a predicted OpenCV camera-from-world matrix."""
    camera = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = camera[:, 2]
    safe_depth = np.maximum(depth, 1e-6)
    x = np.rint(k[0, 0] * camera[:, 0] / safe_depth + k[0, 2]).astype(np.int32)
    y = np.rint(k[1, 1] * camera[:, 1] / safe_depth + k[1, 2]).astype(np.int32)
    valid = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--input-resolution", type=int, default=800)
    parser.add_argument("--estimated-cameras", type=Path, help="VGGT camera_estimates.json")
    parser.add_argument("--use-gt-focal", action="store_true", help="oracle focal-length ablation")
    args = parser.parse_args()
    if args.resolution < 16 or args.resolution > 256:
        parser.error("resolution must be between 16 and 256")

    data = ROOT / "data" / "nerf_lego"
    if args.use_gt_focal and not args.estimated_cameras:
        parser.error("--use-gt-focal requires --estimated-cameras")
    if args.estimated_cameras:
        output_name = "visual_hull_vggt_gt_focal" if args.use_gt_focal else "visual_hull_vggt_fixed_grid"
    elif args.input_resolution == 800:
        output_name = "visual_hull_baseline"
    else:
        output_name = f"visual_hull_oracle_{args.input_resolution}"
    output = ROOT / "results" / output_name
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((data / "transforms_train.json").read_text(encoding="utf-8"))
    cameras = {
        int(Path(frame["file_path"]).name.split("_")[-1]): np.asarray(frame["transform_matrix"])
        for frame in metadata["frames"]
    }
    size = load_mask(data / "train" / f"r_{INPUT_IDS[0]}.png").shape[0]
    focal = size / (2 * np.tan(metadata["camera_angle_x"] / 2))
    if not (16 <= args.input_resolution <= size):
        parser.error(f"input resolution must be between 16 and {size}")
    estimated = None
    if args.estimated_cameras:
        estimated = json.loads(args.estimated_cameras.read_text(encoding="utf-8"))
        if estimated["input_ids"] != list(INPUT_IDS):
            raise ValueError("Estimated camera order differs from baseline input views")
        pred_extrinsics = np.asarray(estimated["predicted_world_to_camera_opencv"])
        pred_intrinsics = np.asarray(estimated["predicted_intrinsics_518px"])
        if args.use_gt_focal:
            pred_intrinsics[:, 0, 0] = focal * args.input_resolution / size
            pred_intrinsics[:, 1, 1] = focal * args.input_resolution / size
        alignment = estimated["alignment_predicted_to_gt"]
        pred_mean = np.asarray(alignment["predicted_camera_mean"])
        gt_mean = np.asarray(alignment["gt_camera_mean"])
        rotation = np.asarray(alignment["row_vector_rotation"])
        scale = float(alignment["scale"])
        if args.input_resolution != 518:
            parser.error("Estimated VGGT cameras require --input-resolution 518")
    axis = np.linspace(-args.radius, args.radius, args.resolution, dtype=np.float32)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.ones(len(points), dtype=bool)

    for view_index, frame_id in enumerate(INPUT_IDS):
        mask = load_mask(data / "train" / f"r_{frame_id}.png")
        if mask.shape != (size, size):
            raise ValueError("All masks must have equal square dimensions")
        if args.input_resolution != size:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (args.input_resolution, args.input_resolution),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        for start in range(0, len(points), 200_000):
            stop = min(start + 200_000, len(points))
            if estimated:
                pred_points = (
                    (points[start:stop] - gt_mean) @ rotation.T / scale + pred_mean
                )
                x, y, valid = project_opencv(
                    pred_points,
                    pred_extrinsics[view_index],
                    pred_intrinsics[view_index],
                    args.input_resolution,
                )
            else:
                x, y, valid = project(
                    points[start:stop],
                    cameras[frame_id],
                    focal * args.input_resolution / size,
                    args.input_resolution,
                )
            inside = np.zeros(stop - start, dtype=bool)
            inside[valid] = mask[y[valid], x[valid]]
            occupied[start:stop] &= inside

    hull = points[occupied]
    if len(hull) == 0:
        raise RuntimeError("No voxels survived silhouette carving; check the cameras")

    per_view = []
    for frame_id in HELDOUT_IDS:
        reference = load_mask(data / "train" / f"r_{frame_id}.png")
        x, y, valid = project(hull, cameras[frame_id], focal, size)
        rendered = np.zeros((size, size), dtype=np.uint8)
        rendered[y[valid], x[valid]] = 255
        # Fill raster gaps between projected voxel centers. This approximate
        # splat size is part of the baseline and must be frozen for comparisons.
        rendered = cv2.dilate(rendered, np.ones((5, 5), np.uint8)) > 0
        intersection = np.logical_and(reference, rendered).sum()
        union = np.logical_or(reference, rendered).sum()
        iou = float(intersection / union) if union else 1.0
        per_view.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5)})
        cv2.imwrite(str(output / f"r_{frame_id}.png"), rendered.astype(np.uint8) * 255)
        overlay = np.zeros((size, size, 3), dtype=np.uint8)
        overlay[np.logical_and(reference, rendered)] = (110, 190, 110)  # green: agreement
        overlay[np.logical_and(~reference, rendered)] = (40, 40, 230)  # red: extra hull
        overlay[np.logical_and(reference, ~rendered)] = (230, 100, 40)  # blue: missed object
        cv2.imwrite(str(output / f"r_{frame_id}_overlay.png"), overlay)

    report = {
        "method": "visual hull from four input alpha masks on a fixed GT-world voxel grid",
        "camera_assumption": (
            "VGGT-estimated input cameras, similarity aligned with GT input centers; GT held-out cameras"
            if estimated else "ground-truth synthetic cameras for input and held-out views"
        ),
        "input_ids": list(INPUT_IDS),
        "heldout_ids": list(HELDOUT_IDS),
        "input_resolution": args.input_resolution,
        "focal_source": "ground truth" if args.use_gt_focal or not estimated else "VGGT estimate",
        "grid_resolution": args.resolution,
        "bounding_radius": args.radius,
        "surviving_voxels": int(len(hull)),
        "metric": "held-out binary silhouette IoU",
        "mean_silhouette_iou": round(float(np.mean([v["silhouette_iou"] for v in per_view])), 5),
        "per_view": per_view,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
