"""Score frozen four-mask visual hulls with annotated and VGGT input cameras."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_view_guidance import (  # noqa: E402
    GRID_SIZE, HELDOUT_IDS, IMAGE_SIZE, INPUT_SIZE, SPLAT_SIZE,
    load_mask, opencv_world_to_camera, project, score_selection,
    directions, select_fixed, select_start,
)
from evaluate_visual_hull import project_opencv  # noqa: E402

SPEC = ROOT / "benchmarks" / "synthetic_estimated_hull_v1.json"
POLICY = ROOT / "results" / "view_guidance_policy" / "report.json"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer" / "estimated_hull_v1"


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    return np.stack([-matrix[:3, :3].T @ matrix[:3, 3] for matrix in extrinsics])


def fit_similarity(predicted: np.ndarray, target: np.ndarray) -> tuple:
    predicted_mean, target_mean = predicted.mean(0), target.mean(0)
    p0, t0 = predicted - predicted_mean, target - target_mean
    u, singular, vt = np.linalg.svd(p0.T @ t0)
    reflection = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ reflection @ vt
    scale = float(np.trace(np.diag(singular) @ reflection) / np.sum(p0**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate input-center similarity fit")
    return scale, rotation, predicted_mean, target_mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-focal", action="store_true", help="post hoc oracle-focal diagnostic, saved separately")
    parser.add_argument("--focal-scale", type=float, default=1.0,
                        help="multiply annotated focal in --gt-focal diagnostic; 1.0 means exact annotated focal")
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--recompute-policy", action="store_true",
                        help="verify frozen input IDs from the selection rule when no policy report exists")
    args = parser.parse_args()
    if not math.isfinite(args.focal_scale) or args.focal_scale <= 0 or (not args.gt_focal and args.focal_scale != 1.0):
        raise ValueError("--focal-scale must be positive and requires --gt-focal")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    camera_report = json.loads((ROOT / spec["camera_report"]).read_text(encoding="utf-8"))
    policy = None if args.recompute_policy else json.loads(POLICY.read_text(encoding="utf-8"))
    if camera_report["overall_status"] != "ok" or camera_report["heldout_images_used"]:
        raise ValueError("Camera report is incomplete or used reserved images")
    if camera_report["source_commit"] != spec["source_commit"] or (policy and policy["dataset_commit"] != spec["source_commit"]):
        raise ValueError("Source revisions differ")
    if list(spec["scenes"]) != list(camera_report["scenes"]):
        raise ValueError("Camera report scene order differs")
    camera_variant = spec.get("camera_variant")
    if camera_variant and camera_variant not in camera_report.get("variants", []):
        raise ValueError("Camera report does not include requested preprocessing variant")
    if spec["heldout_ids"] != list(HELDOUT_IDS) or (policy and policy["heldout_ids"] != spec["heldout_ids"]):
        raise ValueError("Held-out IDs differ")
    if (spec["grid_size"], spec["input_mask_size"], spec["render_size"], spec["render_splat_size"]) != (
        GRID_SIZE, INPUT_SIZE, IMAGE_SIZE, SPLAT_SIZE
    ):
        raise ValueError("Rasterization parameters differ from original policy study")
    lower, upper = spec["grid_bounds_each_axis"]
    if [lower, upper] != [-1.5, 1.5]:
        raise ValueError("Original grid bounds changed")
    axis = np.linspace(lower, upper, GRID_SIZE, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    result = {
        "protocol": str(args.spec.relative_to(ROOT)) if args.spec.is_relative_to(ROOT) else str(args.spec),
        "source_commit": spec["source_commit"],
        "camera_kernel": spec["camera_report_kernel"],
        "camera_variant": camera_variant,
        "input_masks": "annotated alpha masks, same frozen input images in both camera branches",
        "alignment": spec["gauge"],
        "heldout_images_used_for_fitting": False,
        "post_hoc_oracle_focal_diagnostic": args.gt_focal,
        "oracle_focal_scale": args.focal_scale if args.gt_focal else None,
        "input_focal_source": "annotated metadata scaled" if args.gt_focal else "VGGT estimate",
        "caveat": spec["caveat"],
        "scenes": {},
    }
    suffix = "_gt_focal" + ("" if args.focal_scale == 1.0 else f"_{args.focal_scale:g}".replace(".", "p"))
    output = args.output.parent / f"{args.output.name}{suffix}" if args.gt_focal else args.output
    output.mkdir(parents=True, exist_ok=True)
    for scene, ids in spec["scenes"].items():
        camera_row = camera_report["scenes"][scene][camera_variant] if camera_variant else camera_report["scenes"][scene]
        if camera_row["status"] != "ok" or camera_row["input_ids"] != ids:
            raise ValueError(f"VGGT input mismatch for {scene}")
        policy_variant = spec.get("policy_variant", "fixed_4")
        original = policy["scenes"][scene][policy_variant] if policy else None
        if original and (original["selected_ids"] != ids or original["status"] != "ok"):
            raise ValueError(f"Original policy mismatch for {scene}")
        metadata = json.loads((ROOT / "data" / "nerf_synthetic_policy" / scene / "transforms_train.json").read_text(encoding="utf-8"))
        poses = {
            int(Path(frame["file_path"]).name.split("_")[-1]): np.asarray(frame["transform_matrix"], dtype=np.float64)
            for frame in metadata["frames"]
        }
        if args.recompute_policy and select_fixed(directions(poses), len(ids), select_start(directions(poses))) != ids:
            raise ValueError(f"Frozen selection rule did not reproduce for {scene}")
        if not set(ids + spec["heldout_ids"]).issubset(poses):
            raise ValueError(f"Missing frozen frames for {scene}")
        focal = IMAGE_SIZE / (2 * math.tan(metadata["camera_angle_x"] / 2))
        # A convention check independent of VGGT and held-out masks.
        probe = grid[::883]
        for frame_id in ids:
            x_gl, y_gl, valid_gl = project(probe, poses[frame_id], focal * INPUT_SIZE / IMAGE_SIZE, INPUT_SIZE)
            k_gt = np.array([[focal * INPUT_SIZE / IMAGE_SIZE, 0, INPUT_SIZE / 2],
                             [0, focal * INPUT_SIZE / IMAGE_SIZE, INPUT_SIZE / 2], [0, 0, 1]])
            x_cv, y_cv, valid_cv = project_opencv(probe, opencv_world_to_camera(poses[frame_id]), k_gt, INPUT_SIZE)
            mismatch = int(np.count_nonzero(valid_gl != valid_cv))
            mismatch += int(np.count_nonzero((x_gl != x_cv) & valid_gl & valid_cv))
            mismatch += int(np.count_nonzero((y_gl != y_cv) & valid_gl & valid_cv))
            # A single sample on a rounding/clip boundary may differ because
            # matrix inversion and the OpenGL path order float operations differently.
            if mismatch > 1:
                raise ValueError(f"Camera convention check failed for {scene} frame {frame_id}: {mismatch} mismatched pixel/validity values of {len(probe)} probes")
        references = {frame_id: load_mask(scene, frame_id, IMAGE_SIZE) for frame_id in HELDOUT_IDS}
        annotated = score_selection(scene, poses, focal, ids, references, grid)
        if original and (annotated["mean_iou"] != original["mean_iou"] or annotated["heldout_iou"] != original["heldout_iou"]):
            raise ValueError(f"Annotated-camera baseline did not reproduce for {scene}")

        extrinsics = np.asarray(camera_row["predicted_world_to_camera_opencv"], dtype=np.float64)
        intrinsics = np.asarray(camera_row["predicted_intrinsics_px"], dtype=np.float64)
        if extrinsics.shape != (len(ids), 3, 4) or intrinsics.shape != (len(ids), 3, 3):
            raise ValueError(f"Invalid predicted camera shapes for {scene}")
        if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all() or (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
            raise ValueError(f"Invalid predicted camera values for {scene}")
        gauge_count = spec.get("gauge_fit_count", len(ids))
        if gauge_count < 3 or gauge_count > len(ids):
            raise ValueError("Invalid input-center gauge count")
        target_centers = np.stack([poses[frame_id][:3, 3] for frame_id in ids[:gauge_count]])
        predicted_centers = camera_centers(extrinsics[:gauge_count])
        scale, rotation, predicted_mean, target_mean = fit_similarity(predicted_centers, target_centers)
        aligned_centers = scale * (predicted_centers - predicted_mean) @ rotation + target_mean
        radius = float(np.sqrt(np.mean(np.sum((target_centers - target_mean) ** 2, axis=1))))
        center_rms = float(np.sqrt(np.mean(np.sum((aligned_centers - target_centers) ** 2, axis=1))) / radius)
        predicted_forward = np.stack([pose[:3, :3].T @ [0, 0, 1] for pose in extrinsics[:gauge_count]])
        target_forward = np.stack([-poses[frame_id][:3, 2] for frame_id in ids[:gauge_count]])
        forward_cosine = np.sum((predicted_forward @ rotation) * target_forward, axis=1)
        forward_error = float(np.degrees(np.arccos(np.clip(forward_cosine, -1, 1))).mean())
        if abs(center_rms - camera_row["normalized_input_center_rms"]) > 0.00001 or abs(forward_error - camera_row["mean_input_forward_error_degrees"]) > 0.001:
            raise ValueError(f"Camera alignment metrics did not reproduce for {scene}")
        k_input = intrinsics.copy()
        k_input[:, :2, :] *= INPUT_SIZE / spec["vggt_intrinsic_size"]
        if args.gt_focal:
            k_input[:, 0, 0] = focal * args.focal_scale * INPUT_SIZE / IMAGE_SIZE
            k_input[:, 1, 1] = focal * args.focal_scale * INPUT_SIZE / IMAGE_SIZE
        occupied = np.ones(len(grid), dtype=bool)
        for index, frame_id in enumerate(ids):
            mask = load_mask(scene, frame_id, INPUT_SIZE)
            for first in range(0, len(grid), 200_000):
                last = min(first + 200_000, len(grid))
                predicted_grid = (grid[first:last] - target_mean) @ rotation.T / scale + predicted_mean
                x, y, valid = project_opencv(predicted_grid, extrinsics[index], k_input[index], INPUT_SIZE)
                inside = np.zeros(last - first, dtype=bool)
                inside[valid] = mask[y[valid], x[valid]]
                occupied[first:last] &= inside
        hull = grid[occupied]
        scores = {}
        scene_output = output / scene
        scene_output.mkdir(exist_ok=True)
        if len(hull):
            kernel = np.ones((SPLAT_SIZE, SPLAT_SIZE), dtype=np.uint8)
            for frame_id in HELDOUT_IDS:
                x, y, valid = project(hull, poses[frame_id], focal, IMAGE_SIZE)
                rendered = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
                rendered[y[valid], x[valid]] = 255
                rendered = cv2.dilate(rendered, kernel) > 0
                reference = references[frame_id]
                union = np.logical_or(reference, rendered).sum()
                scores[str(frame_id)] = round(float(np.logical_and(reference, rendered).sum() / union) if union else 1.0, 5)
                overlay = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
                overlay[np.logical_and(reference, rendered)] = (110, 190, 110)
                overlay[np.logical_and(~reference, rendered)] = (40, 40, 230)
                overlay[np.logical_and(reference, ~rendered)] = (230, 100, 40)
                cv2.imwrite(str(scene_output / f"r_{frame_id:03}_overlay.png"), overlay)
        estimated_mean = round(float(np.mean(list(scores.values()))), 5) if scores else None
        result["scenes"][scene] = {
            "input_ids": ids,
            "annotated": annotated,
            "estimated": {"status": "ok" if scores else "empty_hull", "surviving_voxels": int(len(hull)),
                          "mean_iou": estimated_mean, "heldout_iou": scores},
            "estimated_minus_annotated_mean_iou": round(estimated_mean - annotated["mean_iou"], 5) if scores else None,
            "input_center_alignment_scale": scale,
            "input_center_normalized_rms": round(center_rms, 5),
            "mean_input_forward_error_degrees": round(forward_error, 3),
            "mean_predicted_fx_518px": round(float(intrinsics[:, 0, 0].mean()), 2),
            "annotated_fx_518px": round(float(focal * spec["vggt_intrinsic_size"] / IMAGE_SIZE), 2),
        }
        (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{scene}: annotated={annotated['mean_iou']}, estimated={estimated_mean}, voxels={len(hull)}", flush=True)


if __name__ == "__main__":
    main()
