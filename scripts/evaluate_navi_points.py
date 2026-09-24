"""Render frozen NAVI held-outs from the two VGGT four-view point clouds.

Both point clouds are similarity-aligned with annotated INPUT camera centers.
Held-out RGB/masks are used only in the final metric calculation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.evaluation import evaluate_directory, json_safe_metrics  # noqa: E402
from evaluate_point_splat import load_ascii_ply  # noqa: E402

DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
TRIAL = ROOT / "results" / "navi_rhino" / "vggt_kaggle"
OUTPUT = ROOT / "results" / "navi_rhino" / "point_heldout"
WORLD_DIVISOR = 100.0


def camera_centers(matrices: np.ndarray) -> np.ndarray:
    return np.stack([-matrix[:3, :3].T @ matrix[:3, 3] for matrix in matrices])


def fit_similarity(predicted: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return row-vector Sim(3) from four predicted to four annotated centers."""
    p_mean, t_mean = predicted.mean(0), target.mean(0)
    p_zero, t_zero = predicted - p_mean, target - t_mean
    u, singular, vt = np.linalg.svd(p_zero.T @ t_zero)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(p_zero**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate or reflected camera-center alignment")
    return scale, rotation, p_mean, t_mean


def render_points(xyz: np.ndarray, rgb: np.ndarray, viewmat: np.ndarray, k: np.ndarray, size: int, radius: int) -> np.ndarray:
    cam = xyz @ viewmat[:3, :3].T + viewmat[:3, 3]
    depth = cam[:, 2]
    safe = np.maximum(depth, 1e-6)
    x = np.rint(k[0, 0] * cam[:, 0] / safe + k[0, 2]).astype(int)
    y = np.rint(k[1, 1] * cam[:, 1] / safe + k[1, 2]).astype(int)
    visible = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    order = np.flatnonzero(visible)[np.argsort(depth[visible])[::-1]]
    bgra = np.zeros((size, size, 4), dtype=np.uint8)
    for index in order:
        color = tuple(int(channel) for channel in rgb[index, ::-1]) + (255,)
        cv2.circle(bgra, (int(x[index]), int(y[index])), radius, color, -1)
    return bgra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-radius", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.point_radius <= 20:
        parser.error("point radius must be between 1 and 20")

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    vggt = json.loads((TRIAL / "navi_rhino_vggt_report.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != vggt["input_ids"] or manifest["heldout_ids"] != vggt["reserved_heldout_ids"]:
        raise ValueError("The VGGT run did not use the frozen NAVI split")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    references = OUTPUT / "reference"
    references.mkdir(parents=True, exist_ok=True)
    for frame_id in manifest["heldout_ids"]:
        shutil.copyfile(DATA / "rgba" / f"{frame_id:03}.png", references / f"r_{frame_id:03}.png")

    target_matrices = []
    for frame_id in manifest["input_ids"]:
        matrix = np.asarray(by_id[frame_id]["world_to_camera_opencv"], dtype=np.float64).copy()
        matrix[:3, 3] /= WORLD_DIVISOR
        target_matrices.append(matrix)
    target_centers = camera_centers(np.stack(target_matrices))
    summary = {
        "dataset": "NAVI v1.0 African black rhino multiview-08-pixel_4xl",
        "input_ids": manifest["input_ids"],
        "heldout_ids": manifest["heldout_ids"],
        "method": "VGGT foreground points rendered as fixed-radius colored circles",
        "point_radius_px": args.point_radius,
        "alignment": "Sim(3) fitted with annotated four input camera centers; held-out cameras are annotated; masks are oracle",
        "variants": {},
    }
    for variant in ("original_background", "white_background"):
        xyz, rgb = load_ascii_ply(TRIAL / f"rhino_{variant}.ply")
        predicted = np.asarray(vggt["variants"][variant]["predicted_world_to_camera_opencv"], dtype=np.float64)
        scale, rotation, p_mean, t_mean = fit_similarity(camera_centers(predicted), target_centers)
        aligned = scale * (xyz - p_mean) @ rotation + t_mean
        destination = OUTPUT / variant
        destination.mkdir(parents=True, exist_ok=True)
        for frame_id in manifest["heldout_ids"]:
            frame = by_id[frame_id]
            viewmat = np.asarray(frame["world_to_camera_opencv"], dtype=np.float64).copy()
            viewmat[:3, 3] /= WORLD_DIVISOR
            k = np.asarray(frame["intrinsic_px"], dtype=np.float64)
            image = render_points(aligned, rgb, viewmat, k, 512, args.point_radius)
            if not cv2.imwrite(str(destination / f"r_{frame_id:03}.png"), image):
                raise RuntimeError(f"Cannot save render for {frame_id}")
        summary["variants"][variant] = {
            "point_count": int(len(xyz)),
            "input_center_rms_after_fit": vggt["variants"][variant]["input_center_rms_after_annotated_sim3"],
            "metrics": json_safe_metrics(evaluate_directory(references, destination)),
        }
    (OUTPUT / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: item["metrics"]["mean"] for name, item in summary["variants"].items()}, indent=2))


if __name__ == "__main__":
    main()
