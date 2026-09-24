"""Fit a generated mesh to four NAVI input silhouettes, then score frozen held-outs.

The `fit` command does not load held-out masks. The `evaluate` command requires
the saved mesh hash and transform; it never changes the transform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
DEFAULT_MESH = ROOT / "results" / "navi_rhino" / "mesh_kaggle" / "rhino_multiview_mesh.glb"
DEFAULT_OUTPUT = ROOT / "results" / "navi_rhino" / "mesh_alignment"
INPUT_IDS = [6, 13, 14, 22]
HELDOUT_IDS = [17, 18, 23, 25, 27, 28, 29, 30]
SEED = 12345
BOUNDS = [(-np.pi, np.pi)] * 3 + [(np.log(0.35), np.log(2.5))] + [(-1.2, 1.2)] * 3


def load_context(mesh_path: Path) -> tuple[np.ndarray, dict, str]:
    mesh_hash = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    mesh = trimesh.load(mesh_path, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 15_000 or not np.isfinite(vertices).all():
        raise ValueError("Expected a finite triangular mesh with at least 15,000 vertices")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != INPUT_IDS or manifest["heldout_ids"] != HELDOUT_IDS:
        raise ValueError("Unexpected frozen NAVI input/held-out split")
    return vertices, {row["frame_id"]: row for row in manifest["frames"]}, mesh_hash


def load_views(ids: list[int], by_id: dict, size: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    views = []
    for frame_id in ids:
        frame = by_id[frame_id]
        view = np.asarray(frame["world_to_camera_opencv"], dtype=np.float64).copy()
        view[:3, 3] /= 100.0
        intrinsic = np.asarray(frame["intrinsic_px"], dtype=np.float64).copy()
        intrinsic[:2] *= size / 512.0
        image = cv2.imread(str(DATA / "mask" / f"{frame_id:03}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (512, 512):
            raise FileNotFoundError(f"Missing NAVI mask for {frame_id}")
        mask = cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST) > 127
        views.append((frame_id, view, intrinsic, mask))
    return views


def transform(vertices: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_euler("xyz", parameters[:3]).as_matrix()
    return vertices @ rotation.T * np.exp(parameters[3]) + parameters[4:7]


def raster(points: np.ndarray, view: np.ndarray, intrinsic: np.ndarray, size: int, kernel: np.ndarray) -> np.ndarray:
    camera = points @ view[:3, :3].T + view[:3, 3]
    depth = camera[:, 2]
    positive = depth > 1e-5
    x = np.rint(intrinsic[0, 0] * camera[positive, 0] / depth[positive] + intrinsic[0, 2]).astype(np.int32)
    y = np.rint(intrinsic[1, 1] * camera[positive, 1] / depth[positive] + intrinsic[1, 2]).astype(np.int32)
    valid = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[y[valid], x[valid]] = 1
    return cv2.dilate(mask, kernel) > 0


def score(points: np.ndarray, views: list, kernel_size: int) -> tuple[float, list[dict]]:
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    rows = []
    for frame_id, view, intrinsic, reference in views:
        predicted = raster(points, view, intrinsic, reference.shape[0], kernel)
        union = np.logical_or(predicted, reference).sum()
        iou = float(np.logical_and(predicted, reference).sum() / union) if union else 0.0
        rows.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5)})
    return float(np.mean([row["silhouette_iou"] for row in rows])), rows


def fit(mesh_path: Path, output: Path) -> None:
    vertices, by_id, mesh_hash = load_context(mesh_path)
    rng = np.random.default_rng(SEED)
    sample = vertices[rng.choice(len(vertices), size=15_000, replace=False)]
    views = load_views(INPUT_IDS, by_id, 128)
    evaluations = 0

    def objective(parameters: np.ndarray) -> float:
        nonlocal evaluations
        evaluations += 1
        mean, _ = score(transform(sample, parameters), views, 3)
        return 1.0 - mean

    start = time.perf_counter()
    result = differential_evolution(objective, BOUNDS, maxiter=50, popsize=10, seed=SEED,
                                    tol=0.005, polish=False, workers=1)
    polished = minimize(objective, result.x, method="Powell", bounds=BOUNDS,
                        options={"maxiter": 20, "maxfev": 600, "xtol": 0.002, "ftol": 0.002})
    parameters = polished.x if polished.fun < result.fun else result.x
    input_mean, input_rows = score(transform(sample, parameters), views, 3)
    report = {
        "mesh_sha256": mesh_hash,
        "input_ids": INPUT_IDS,
        "reserved_heldout_ids": HELDOUT_IDS,
        "fit_uses_heldout_masks": False,
        "coordinate_transform": "NAVI_world_divided_by_100 = exp(log_scale) * R_xyz_euler(mesh_xyz) + translation",
        "parameters_xyz_euler_log_scale_translation": [float(x) for x in parameters],
        "sample_seed": SEED,
        "sampled_vertex_count": len(sample),
        "fit_resolution": 128,
        "fit_occupancy_dilation": 3,
        "differential_evolution_maxiter": 50,
        "differential_evolution_popsize": 10,
        "objective_evaluations": evaluations,
        "fit_seconds": round(time.perf_counter() - start, 2),
        "mean_input_silhouette_iou": round(input_mean, 5),
        "per_input_view": input_rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "input_only_alignment.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"alignment": str(path), "mean_input_silhouette_iou": report["mean_input_silhouette_iou"],
                      "fit_seconds": report["fit_seconds"]}, indent=2), flush=True)


def evaluate(mesh_path: Path, output: Path) -> None:
    vertices, by_id, mesh_hash = load_context(mesh_path)
    alignment = json.loads((output / "input_only_alignment.json").read_text(encoding="utf-8"))
    if alignment["mesh_sha256"] != mesh_hash or alignment["input_ids"] != INPUT_IDS:
        raise ValueError("Alignment does not match this mesh and frozen input split")
    parameters = np.asarray(alignment["parameters_xyz_euler_log_scale_translation"], dtype=np.float64)
    if parameters.shape != (7,) or not np.isfinite(parameters).all():
        raise ValueError("Invalid frozen similarity transform")
    views = load_views(HELDOUT_IDS, by_id, 512)
    points = transform(vertices, parameters)
    mean, rows = score(points, views, 5)
    output.mkdir(parents=True, exist_ok=True)
    kernel = np.ones((5, 5), dtype=np.uint8)
    for frame_id, view, intrinsic, reference in views:
        predicted = raster(points, view, intrinsic, 512, kernel)
        cv2.imwrite(str(output / f"r_{frame_id:03}.png"), predicted.astype(np.uint8) * 255)
        overlay = np.zeros((512, 512, 3), dtype=np.uint8)
        overlay[np.logical_and(reference, predicted)] = (110, 190, 110)
        overlay[np.logical_and(~reference, predicted)] = (40, 40, 230)
        overlay[np.logical_and(reference, ~predicted)] = (230, 100, 40)
        cv2.imwrite(str(output / f"r_{frame_id:03}_overlay.png"), overlay)
    report = {"mesh_sha256": mesh_hash, "alignment_file": "input_only_alignment.json",
              "heldout_ids": HELDOUT_IDS, "evaluation_resolution": 512,
              "occupancy_dilation": 5, "uses_heldout_masks_for_fitting": False,
              "rasterizer": "project every mesh vertex, then 5x5 occupancy dilation; not triangle filled",
              "mean_heldout_silhouette_iou": round(mean, 5), "per_view": rows}
    (output / "heldout_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mean_heldout_silhouette_iou": report["mean_heldout_silhouette_iou"],
                      "per_view": rows}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "evaluate"])
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (fit if args.command == "fit" else evaluate)(args.mesh, args.output_dir)


if __name__ == "__main__":
    main()
