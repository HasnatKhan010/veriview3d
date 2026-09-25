"""Oracle-aligned held-out projection diagnostic for the CO3D apple cloud.

Ground-truth input camera centers provide Sim(3) alignment. Foreground is a
red-pixel heuristic. Neither is available in a generic phone-photo workflow.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE = "110_13051_23361"
INPUT_IDS = (40, 80, 120, 160)
HELDOUT_IDS = (1, 200)


def load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.strip() == "end_header":
                break
        values = np.loadtxt(stream, ndmin=2)
    return values[:, :3], values[:, 3:6].astype(np.uint8)


def camera_center(row: dict) -> np.ndarray:
    rotation = np.asarray(row["R"], dtype=np.float64)
    translation = np.asarray(row["T"], dtype=np.float64)
    return -translation @ rotation.T


def align_points(points: np.ndarray, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred_mean, target_mean = predicted.mean(0), target.mean(0)
    pred_zero, target_zero = predicted - pred_mean, target - target_mean
    u, singular, vt = np.linalg.svd(pred_zero.T @ target_zero)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    scale = float(np.trace(np.diag(singular) @ correction) / np.sum(pred_zero**2))
    return scale * (points - pred_mean) @ rotation + target_mean


def project(points: np.ndarray, row: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = points @ np.asarray(row["R"], dtype=np.float64) + np.asarray(row["T"], dtype=np.float64)
    depth = camera[:, 2]
    focal = np.asarray(row["focal_length"], dtype=np.float64)
    principal = np.asarray(row["principal_point"], dtype=np.float64)
    safe = np.maximum(depth, 1e-8)
    ndc = camera[:, :2] / safe[:, None] * focal + principal
    # CO3D's legacy ndc_norm_image_bounds format has +x left, +y up.
    pixel_x = np.rint((1 - ndc[:, 0]) * width / 2).astype(np.int32)
    pixel_y = np.rint((1 - ndc[:, 1]) * height / 2).astype(np.int32)
    valid = (depth > 0) & (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
    return pixel_x, pixel_y, valid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, help="Frozen alternate CO3D apple split")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = ROOT / "data" / "co3d_apple"
    output = args.output or ROOT / "results" / "co3d_apple_heldout"
    output.mkdir(parents=True, exist_ok=True)
    input_ids, heldout_ids = INPUT_IDS, HELDOUT_IDS
    spec = None
    if args.spec:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if spec["sequence"] != SEQUENCE or spec["input_ids"] != list(INPUT_IDS):
            raise ValueError("Benchmark sequence or original four inputs differ")
        input_ids, heldout_ids = tuple(spec["input_ids"]), tuple(spec["heldout_ids"])
        if set(input_ids) & set(heldout_ids) or len(set(heldout_ids)) != len(heldout_ids):
            raise ValueError("Input and reserved frame IDs overlap or repeat")
    rows = json.load(gzip.open(dataset / "apple_test.jgz", "rt"))[SEQUENCE]
    by_id = {int(Path(row["filepath"]).stem.replace("frame", "")): row for row in rows}
    if not set(input_ids + heldout_ids).issubset(by_id):
        raise ValueError("Frozen CO3D split contains a missing camera annotation")
    report = json.loads((ROOT / "results" / "co3d_apple_trial" / "co3d_apple_report.json").read_text())
    if report["sequence"] != SEQUENCE or report["input_ids"] != list(input_ids):
        raise ValueError("Point-cloud run used a different CO3D sequence or inputs")
    if spec and report["dataset_commit"] != spec["source_commit"]:
        raise ValueError("Point-cloud run and frozen benchmark use different source revisions")
    extrinsics = np.asarray(report["predicted_world_to_camera_opencv"], dtype=np.float64)
    predicted_centers = np.stack([-matrix[:3, :3].T @ matrix[:3, 3] for matrix in extrinsics])
    target_centers = np.stack([camera_center(by_id[index]) for index in input_ids])
    points, colors = load_ply(ROOT / "results" / "co3d_apple_trial" / "apple_red_points.ply")
    if len(points) != report["point_count"]:
        raise ValueError("Point-cloud vertex count differs from the frozen run report")
    aligned = align_points(points, predicted_centers, target_centers)
    results = []
    for frame_id in heldout_ids:
        path = dataset / SEQUENCE / f"frame{frame_id:06d}.jpg"
        reference = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if reference is None:
            raise FileNotFoundError(path)
        height, width = reference.shape[:2]
        pixel_x, pixel_y, valid = project(aligned, by_id[frame_id], width, height)
        canvas = np.full_like(reference, 255)
        visible = np.zeros((height, width), dtype=np.uint8)
        # Depth-order drawing is only a rough point renderer; use a 3-pixel disk.
        camera = aligned @ np.asarray(by_id[frame_id]["R"]) + np.asarray(by_id[frame_id]["T"])
        order = np.argsort(camera[:, 2])[::-1]
        for index in order:
            if valid[index]:
                center = (int(pixel_x[index]), int(pixel_y[index]))
                cv2.circle(canvas, center, 2, colors[index, ::-1].tolist(), -1)
                cv2.circle(visible, center, 2, 255, -1)
        b, g, r = [reference[:, :, channel].astype(np.int16) for channel in range(3)]
        heuristic_mask = (r - g > 45) & (r - b > 35) & (r > 64)
        intersection = int(np.logical_and(visible > 0, heuristic_mask).sum())
        union = int(np.logical_or(visible > 0, heuristic_mask).sum())
        result = {
            "frame_id": frame_id,
            "projected_points_in_frame": int(valid.sum()),
            "heuristic_red_pixels": int(heuristic_mask.sum()),
            "rendered_mask_pixels": int((visible > 0).sum()),
            "heuristic_silhouette_iou": round(intersection / union, 5) if union else None,
        }
        results.append(result)
        cv2.imwrite(str(output / f"frame{frame_id:06d}_render.png"), canvas)
        cv2.imwrite(str(output / f"frame{frame_id:06d}_mask.png"), heuristic_mask.astype(np.uint8) * 255)
    summary = {
        "input_ids": list(input_ids),
        "heldout_ids": list(heldout_ids),
        "protocol": str(args.spec) if args.spec else "original two-view pilot",
        "oracle": "Sim(3) fitted to annotated input camera centers",
        "mask": "unvalidated red-pixel heuristic",
        "renderer": "depth-sorted radius-2 colored points",
        "frame_results": results,
        "mean_heuristic_silhouette_iou": round(float(np.mean([row["heuristic_silhouette_iou"] for row in results])), 5),
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
