"""Preflight a four-mask hull in VGGT's own coordinate frame, without GT poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_points import camera_centers, fit_similarity, load_ascii_ply  # noqa: E402
from evaluate_navi_hull import project  # noqa: E402

DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
TRIAL = ROOT / "results" / "navi_rhino" / "vggt_kaggle"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=160)
    args = parser.parse_args()
    if not 32 <= args.resolution <= 192:
        parser.error("resolution must be between 32 and 192")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((TRIAL / "navi_rhino_vggt_report.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != report["input_ids"]:
        raise ValueError("VGGT input IDs differ from the frozen split")
    variant = report["variants"]["original_background"]
    poses = np.asarray(variant["predicted_world_to_camera_opencv"], dtype=np.float64)
    ks = np.asarray(variant["predicted_intrinsics_px"], dtype=np.float64).copy()
    ks[:, :2, :] *= 512 / 518
    xyz, _ = load_ascii_ply(TRIAL / "rhino_original_background.ply")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    annotated = np.stack([np.asarray(by_id[frame_id]["world_to_camera_opencv"], dtype=np.float64) for frame_id in manifest["input_ids"]])
    annotated[:, :3, 3] /= 100.0
    scale, rotation, predicted_mean, target_mean = fit_similarity(camera_centers(poses), camera_centers(annotated))
    aligned_xyz = scale * (xyz[:100] - predicted_mean) @ rotation + target_mean
    projection_errors = []
    for pose in poses:
        center = -pose[:3, :3].T @ pose[:3, 3]
        aligned_center = scale * (center - predicted_mean) @ rotation + target_mean
        aligned_rotation = pose[:3, :3] @ rotation
        aligned_translation = -aligned_rotation @ aligned_center
        raw_camera = xyz[:100] @ pose[:3, :3].T + pose[:3, 3]
        aligned_camera = aligned_xyz @ aligned_rotation.T + aligned_translation
        projection_errors.append(float(np.max(np.abs(aligned_camera - scale * raw_camera))))
    if max(projection_errors) > 1e-6:
        raise ValueError(f"Sim(3) camera gauge changed projections: {projection_errors}")
    lower, upper = np.percentile(xyz, [1, 99], axis=0)
    span = upper - lower
    lower -= 0.35 * span
    upper += 0.35 * span
    axes = [np.linspace(lo, hi, args.resolution, dtype=np.float32) for lo, hi in zip(lower, upper)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = np.ones(len(grid), dtype=bool)
    per_view = []
    for index, frame_id in enumerate(manifest["input_ids"]):
        mask = cv2.imread(str(DATA / "mask" / f"{frame_id:03}.png"), cv2.IMREAD_GRAYSCALE) > 127
        inside = np.zeros(len(grid), dtype=bool)
        for first in range(0, len(grid), 200_000):
            last = min(first + 200_000, len(grid))
            x, y, valid = project(grid[first:last], poses[index], ks[index], 512)
            chunk_inside = np.zeros(last - first, dtype=bool)
            chunk_inside[valid] = mask[y[valid], x[valid]]
            inside[first:last] = chunk_inside
        occupied &= inside
        per_view.append({"frame_id": frame_id, "mask_projected_voxels": int(inside.sum())})
    hull_aligned = scale * (grid[occupied] - predicted_mean) @ rotation + target_mean
    output = ROOT / "results" / "navi_rhino" / f"estimated_hull_preflight_{args.resolution}"
    output.mkdir(parents=True, exist_ok=True)
    heldout = []
    for frame_id in manifest["heldout_ids"]:
        viewmat = np.asarray(by_id[frame_id]["world_to_camera_opencv"], dtype=np.float64).copy()
        viewmat[:3, 3] /= 100.0
        k = np.asarray(by_id[frame_id]["intrinsic_px"], dtype=np.float64)
        x, y, valid = project(hull_aligned, viewmat, k, 512)
        projection = np.zeros((512, 512), dtype=np.uint8)
        projection[y[valid], x[valid]] = 255
        rendered = cv2.dilate(projection, np.ones((5, 5), dtype=np.uint8)) > 0
        reference = cv2.imread(str(DATA / "mask" / f"{frame_id:03}.png"), cv2.IMREAD_GRAYSCALE) > 127
        intersection = np.logical_and(reference, rendered).sum()
        union = np.logical_or(reference, rendered).sum()
        heldout.append({"frame_id": frame_id, "silhouette_iou": round(float(intersection / union) if union else 1.0, 5)})
        cv2.imwrite(str(output / f"r_{frame_id:03}.png"), rendered.astype(np.uint8) * 255)
        overlay = np.zeros((512, 512, 3), dtype=np.uint8)
        overlay[np.logical_and(reference, rendered)] = (110, 190, 110)
        overlay[np.logical_and(~reference, rendered)] = (40, 40, 230)
        overlay[np.logical_and(reference, ~rendered)] = (230, 100, 40)
        cv2.imwrite(str(output / f"r_{frame_id:03}_overlay.png"), overlay)
    result = {
        "source": "VGGT original-background point PLY and predicted cameras",
        "alignment_scale_from_four_annotated_input_centers": scale,
        "max_camera_coordinate_difference_after_alignment": max(projection_errors),
        "resolution": args.resolution,
        "bounds": [lower.tolist(), upper.tolist()],
        "surviving_voxels": int(occupied.sum()),
        "per_view": per_view,
        "mean_heldout_silhouette_iou": round(float(np.mean([item["silhouette_iou"] for item in heldout])), 5),
        "heldout": heldout,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
