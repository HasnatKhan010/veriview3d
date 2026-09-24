"""Compare NAVI four-mask visual hulls with annotated and VGGT cameras.

Estimated-camera branches use a Sim(3) fit to annotated INPUT camera centers.
Known intrinsics/poses are oracle diagnostics. Held-out masks are evaluation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_points import camera_centers, fit_similarity  # noqa: E402

DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
TRIAL = ROOT / "results" / "navi_rhino" / "vggt_kaggle"
WORLD_DIVISOR = 100.0


def project(points: np.ndarray, viewmat: np.ndarray, k: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    depth = camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    x = np.rint(k[0, 0] * camera[:, 0] / safe + k[0, 2]).astype(np.int32)
    y = np.rint(k[1, 1] * camera[:, 1] / safe + k[1, 2]).astype(np.int32)
    valid = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def load_mask(frame_id: int) -> np.ndarray:
    image = cv2.imread(str(DATA / "mask" / f"{frame_id:03}.png"), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (512, 512):
        raise ValueError(f"Missing 512-pixel NAVI mask for {frame_id}")
    return image > 127


def annotated_camera(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    viewmat = np.asarray(frame["world_to_camera_opencv"], dtype=np.float64).copy()
    viewmat[:3, 3] /= WORLD_DIVISOR
    return viewmat, np.asarray(frame["intrinsic_px"], dtype=np.float64)


def carve(grid: np.ndarray, inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
          predicted_alignment: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None) -> np.ndarray:
    occupied = np.ones(len(grid), dtype=bool)
    for viewmat, k, mask in inputs:
        size = mask.shape[0]
        for first in range(0, len(grid), 200_000):
            last = min(first + 200_000, len(grid))
            points = grid[first:last]
            if predicted_alignment is not None:
                scale, rotation, p_mean, t_mean = predicted_alignment
                points = (points - t_mean) @ rotation.T / scale + p_mean
            x, y, valid = project(points, viewmat, k, size)
            inside = np.zeros(last - first, dtype=bool)
            inside[valid] = mask[y[valid], x[valid]]
            occupied[first:last] &= inside
    return grid[occupied]


def evaluate(hull: np.ndarray, heldout_ids: list[int], by_id: dict, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    per_view = []
    for frame_id in heldout_ids:
        viewmat, k = annotated_camera(by_id[frame_id])
        x, y, valid = project(hull, viewmat, k, 512)
        projected = np.zeros((512, 512), dtype=np.uint8)
        projected[y[valid], x[valid]] = 255
        rendered = cv2.dilate(projected, np.ones((5, 5), dtype=np.uint8)) > 0
        reference = load_mask(frame_id)
        intersection = np.logical_and(reference, rendered).sum()
        union = np.logical_or(reference, rendered).sum()
        iou = float(intersection / union) if union else 1.0
        per_view.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5)})
        cv2.imwrite(str(destination / f"r_{frame_id:03}.png"), rendered.astype(np.uint8) * 255)
        overlay = np.zeros((512, 512, 3), dtype=np.uint8)
        overlay[np.logical_and(reference, rendered)] = (110, 190, 110)
        overlay[np.logical_and(~reference, rendered)] = (40, 40, 230)
        overlay[np.logical_and(reference, ~rendered)] = (230, 100, 40)
        cv2.imwrite(str(destination / f"r_{frame_id:03}_overlay.png"), overlay)
    return {
        "surviving_voxels": int(len(hull)),
        "mean_silhouette_iou": round(float(np.mean([case["silhouette_iou"] for case in per_view])), 5),
        "per_view": per_view,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--include-principal", action="store_true", help="Evaluate the frozen camera-centered VGGT crop too")
    args = parser.parse_args()
    if not 32 <= args.resolution <= 192:
        parser.error("resolution must be between 32 and 192")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    vggt = json.loads((TRIAL / "navi_rhino_vggt_report.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != vggt["input_ids"] or manifest["heldout_ids"] != vggt["reserved_heldout_ids"]:
        raise ValueError("VGGT result differs from the frozen NAVI split")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    axis = np.linspace(-1.5, 1.5, args.resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    target_cameras = [annotated_camera(by_id[frame_id]) for frame_id in manifest["input_ids"]]
    target_centers = camera_centers(np.stack([viewmat for viewmat, _ in target_cameras]))
    output = ROOT / "results" / "navi_rhino" / f"visual_hull_{args.resolution}"
    report = {
        "dataset": "NAVI v1.0 African black rhino multiview-08-pixel_4xl",
        "input_ids": manifest["input_ids"],
        "heldout_ids": manifest["heldout_ids"],
        "grid_resolution": args.resolution,
        "bounding_radius": 1.5,
        "heldout_camera_assumption": "annotated cameras and masks, evaluation only",
        "input_mask_assumption": "annotated masks in all branches",
        "rasterization": "project voxel centers and dilate by fixed 5x5 kernel",
        "branches": {},
    }
    oracle_inputs = [(viewmat, k, load_mask(frame_id)) for frame_id, (viewmat, k) in zip(manifest["input_ids"], target_cameras)]
    oracle_hull = carve(grid, oracle_inputs, None)
    report["branches"]["annotated_pose_and_intrinsics"] = evaluate(
        oracle_hull, manifest["heldout_ids"], by_id, output / "annotated_pose_and_intrinsics"
    )
    print(f"annotated_pose_and_intrinsics: {report['branches']['annotated_pose_and_intrinsics']['mean_silhouette_iou']}", flush=True)

    for variant in ("original_background", "white_background"):
        variant_report = vggt["variants"][variant]
        predicted_cameras = np.asarray(variant_report["predicted_world_to_camera_opencv"], dtype=np.float64)
        predicted_intrinsics = np.asarray(variant_report["predicted_intrinsics_px"], dtype=np.float64)
        alignment = fit_similarity(camera_centers(predicted_cameras), target_centers)
        for use_annotated_k in (False, True):
            label = f"{variant}_{'annotated_intrinsics' if use_annotated_k else 'estimated_intrinsics'}"
            inputs = []
            for index, frame_id in enumerate(manifest["input_ids"]):
                mask = cv2.resize(load_mask(frame_id).astype(np.uint8), (518, 518), interpolation=cv2.INTER_NEAREST) > 0
                k = (target_cameras[index][1] * (518 / 512)) if use_annotated_k else predicted_intrinsics[index]
                if use_annotated_k:
                    k[2, 2] = 1.0
                inputs.append((predicted_cameras[index], k, mask))
            hull = carve(grid, inputs, alignment)
            if len(hull) == 0:
                report["branches"][label] = {"surviving_voxels": 0, "error": "empty hull"}
            else:
                report["branches"][label] = evaluate(hull, manifest["heldout_ids"], by_id, output / label)
            print(f"{label}: {report['branches'][label].get('mean_silhouette_iou', 'empty hull')}", flush=True)
    if args.include_principal:
        principal_data = ROOT / "data" / "navi_rhino" / "principal_crop_upload"
        principal_trial = ROOT / "results" / "navi_rhino" / "principal_vggt_kaggle"
        principal_manifest = json.loads((principal_data / "camera_crop_manifest.json").read_text(encoding="utf-8"))
        principal_report = json.loads((principal_trial / "navi_rhino_principal_vggt_report.json").read_text(encoding="utf-8"))
        if (principal_manifest["input_ids"] != manifest["input_ids"]
                or principal_manifest["reserved_heldout_ids"] != manifest["heldout_ids"]
                or principal_report["input_ids"] != manifest["input_ids"]):
            raise ValueError("Principal-crop result differs from frozen NAVI split")
        predicted_cameras = np.asarray(principal_report["predicted_world_to_camera_opencv"], dtype=np.float64)
        predicted_intrinsics = np.asarray(principal_report["predicted_intrinsics_px"], dtype=np.float64)
        if predicted_cameras.shape != (4, 3, 4) or predicted_intrinsics.shape != (4, 3, 3):
            raise ValueError("Unexpected principal-crop VGGT camera arrays")
        alignment = fit_similarity(camera_centers(predicted_cameras), target_centers)
        inputs = []
        for index, frame_id in enumerate(manifest["input_ids"]):
            rgba = cv2.imread(str(principal_data / f"principal_{frame_id:03}.png"), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape != (512, 512, 4):
                raise ValueError(f"Missing principal crop for {frame_id}")
            mask = cv2.resize((rgba[:, :, 3] > 127).astype(np.uint8), (518, 518), interpolation=cv2.INTER_NEAREST) > 0
            inputs.append((predicted_cameras[index], predicted_intrinsics[index], mask))
        hull = carve(grid, inputs, alignment)
        label = "principal_crop_estimated_intrinsics"
        report["branches"][label] = evaluate(hull, manifest["heldout_ids"], by_id, output / label) if len(hull) else {
            "surviving_voxels": 0, "error": "empty hull",
        }
        print(f"{label}: {report['branches'][label].get('mean_silhouette_iou', 'empty hull')}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
