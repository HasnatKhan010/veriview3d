"""Exploratory leave-one-input-out mask consistency using VGGT cameras only.

This post hoc diagnostic uses the four input alpha masks and predicted cameras.
It does not read annotated cameras or any reserved view. Its score is not a
calibrated reconstruction-quality predictor.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
CAMERAS = ROOT / "results" / "synthetic_camera_transfer" / "gpu_v1" / "synthetic_camera_transfer_report.json"
IMAGES = ROOT / "data" / "nerf_synthetic_policy"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer" / "input_consistency_posthoc.json"
SIZE = 256
GRID = 64
SPLAT = 5


def project(points: np.ndarray, matrix: np.ndarray, k: np.ndarray) -> tuple:
    camera = points @ matrix[:3, :3].T + matrix[:3, 3]
    z = camera[:, 2]
    safe = np.maximum(z, 1e-6)
    x = np.rint(k[0, 0] * camera[:, 0] / safe + k[0, 2]).astype(np.int32)
    y = np.rint(k[1, 1] * camera[:, 1] / safe + k[1, 2]).astype(np.int32)
    valid = (z > 0) & (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
    return x, y, valid


def ray_center(mask: np.ndarray, matrix: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        raise ValueError("Input mask has too few foreground pixels")
    xmin, xmax, ymin, ymax = xs.min(), xs.max(), ys.min(), ys.max()
    u, v = (xmin + xmax) / 2, (ymin + ymax) / 2
    ray_cam = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
    direction = matrix[:3, :3].T @ ray_cam
    direction /= np.linalg.norm(direction)
    center = -matrix[:3, :3].T @ matrix[:3, 3]
    angular_radius = max((xmax - xmin) / (2 * k[0, 0]), (ymax - ymin) / (2 * k[1, 1]))
    return center, direction, float(angular_radius)


def infer_grid(masks: list[np.ndarray], matrices: np.ndarray, ks: np.ndarray) -> tuple[np.ndarray, dict]:
    rays = [ray_center(mask, matrix, k) for mask, matrix, k in zip(masks, matrices, ks)]
    identity = np.eye(3)
    normal = sum((identity - np.outer(direction, direction) for _, direction, _ in rays), np.zeros((3, 3)))
    rhs = sum(((identity - np.outer(direction, direction)) @ center for center, direction, _ in rays), np.zeros(3))
    condition = float(np.linalg.cond(normal))
    if not np.isfinite(condition) or condition > 1e6:
        raise ValueError("Input mask-center rays do not triangulate a stable center")
    object_center = np.linalg.solve(normal, rhs)
    distances = [np.linalg.norm(object_center - camera_center) for camera_center, _, _ in rays]
    half_extent = float(1.25 * max(distance * angular_radius for distance, (_, _, angular_radius) in zip(distances, rays)))
    if not np.isfinite(half_extent) or half_extent <= 0:
        raise ValueError("Invalid inferred object extent")
    axes = [np.linspace(value - half_extent, value + half_extent, GRID, dtype=np.float32) for value in object_center]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return points, {"center": object_center.tolist(), "half_extent": half_extent, "ray_condition_number": condition}


def carve(points: np.ndarray, masks: list[np.ndarray], matrices: np.ndarray, ks: np.ndarray, selected: list[int]) -> np.ndarray:
    occupied = np.ones(len(points), dtype=bool)
    for index in selected:
        x, y, valid = project(points, matrices[index], ks[index])
        inside = np.zeros(len(points), dtype=bool)
        inside[valid] = masks[index][y[valid], x[valid]]
        occupied &= inside
    return points[occupied]


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    cameras = json.loads(CAMERAS.read_text(encoding="utf-8"))
    if cameras["overall_status"] != "ok" or cameras["heldout_images_used"] or cameras["source_commit"] != spec["source_commit"]:
        raise ValueError("Camera report violates the frozen input split")
    result = {
        "post_hoc": True,
        "method": "four input alpha masks, VGGT poses/intrinsics, mask-bbox ray triangulation, 64^3 1.25x angular-radius grid, 3-mask hull to omitted input mask, 5-pixel rasterizer",
        "annotated_cameras_used": False,
        "reserved_images_used": False,
        "caveat": "Input self-consistency can be high for a jointly wrong camera set and varies with object shape/mask quality. Not a calibrated retake or confidence rule.",
        "scenes": {},
    }
    for scene, ids in spec["scenes"].items():
        row = cameras["scenes"][scene]
        if row["status"] != "ok" or row["input_ids"] != ids:
            raise ValueError(f"Input IDs differ for {scene}")
        matrices = np.asarray(row["predicted_world_to_camera_opencv"], dtype=np.float64)
        ks = np.asarray(row["predicted_intrinsics_px"], dtype=np.float64).copy()
        if matrices.shape != (4, 3, 4) or ks.shape != (4, 3, 3):
            raise ValueError(f"Invalid camera arrays for {scene}")
        ks[:, :2, :] *= SIZE / 518
        masks = []
        for frame_id in ids:
            image = cv2.imread(str(IMAGES / scene / "train" / f"r_{frame_id}.png"), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (800, 800, 4):
                raise ValueError(f"Missing source RGBA input for {scene} frame {frame_id}")
            alpha = cv2.resize(image[:, :, 3], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            masks.append(alpha > 127)
        grid, geometry = infer_grid(masks, matrices, ks)
        folds = []
        for omitted in range(4):
            hull = carve(grid, masks, matrices, ks, [i for i in range(4) if i != omitted])
            rendered = np.zeros((SIZE, SIZE), dtype=np.uint8)
            if len(hull):
                x, y, valid = project(hull, matrices[omitted], ks[omitted])
                rendered[y[valid], x[valid]] = 255
                rendered = cv2.dilate(rendered, np.ones((SPLAT, SPLAT), dtype=np.uint8))
            predicted = rendered > 0
            reference = masks[omitted]
            union = np.logical_or(reference, predicted).sum()
            iou = float(np.logical_and(reference, predicted).sum() / union) if union else 1.0
            folds.append({"omitted_input_id": ids[omitted], "three_mask_hull_voxels": int(len(hull)),
                          "input_silhouette_iou": round(iou, 5)})
        result["scenes"][scene] = {**geometry, "four_mask_hull_voxels": int(len(carve(grid, masks, matrices, ks, list(range(4))))),
                                   "folds": folds, "mean_input_loo_iou": round(float(np.mean([item["input_silhouette_iou"] for item in folds])), 5)}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({scene: {"mean_loo_iou": row["mean_input_loo_iou"],
                              "per_input": [item["input_silhouette_iou"] for item in row["folds"]],
                              "four_mask_voxels": row["four_mask_hull_voxels"]}
                      for scene, row in result["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
