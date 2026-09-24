"""Compare fixed and angular-guided four/five-view selection on synthetic objects.

This is an oracle-camera, oracle-mask *policy isolation* experiment. Every
candidate camera pose is known from dataset metadata before selection. It is
not an end-to-end phone-photo test and cannot validate learned camera poses.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from urllib.request import urlretrieve

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.view_guidance import recommend_next_view  # noqa: E402
from veriview3d.evidence import point_view_support  # noqa: E402

DATA_COMMIT = "ba2938ee53ed123b179e1fc1b1adad58ae83c97e"
BASE = f"https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/{DATA_COMMIT}"
DEVELOPMENT_SCENES = ("chair", "hotdog", "mic")
EVALUATION_SCENES = ("drums", "ficus", "ship")
SCENES = DEVELOPMENT_SCENES + EVALUATION_SCENES
HELDOUT_IDS = (10, 20, 30, 40, 50, 60, 70, 80)
START_AZIMUTH_DEG = 0
START_ELEVATION_DEG = 20
GRID_SIZE = 96
IMAGE_SIZE = 800
INPUT_SIZE = 400
SPLAT_SIZE = 7
COVERAGE_SIZE = 200


def fetch(scene: str, relative: str) -> Path:
    path = ROOT / "data" / "nerf_synthetic_policy" / scene / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading {scene}/{relative}", flush=True)
        urlretrieve(f"{BASE}/{scene}/{relative}", path)
    return path


def directions(poses: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    result = {}
    for frame_id, pose in poses.items():
        ray = pose[:3, 3]
        result[frame_id] = ray / np.linalg.norm(ray)
    return result


def select_start(vectors: dict[int, np.ndarray]) -> int:
    elevation = math.radians(START_ELEVATION_DEG)
    azimuth = math.radians(START_AZIMUTH_DEG)
    target = np.array([
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    ])
    eligible = [i for i in sorted(vectors) if i not in HELDOUT_IDS]
    return max(eligible, key=lambda i: float(vectors[i] @ target))


def select_fixed(vectors: dict[int, np.ndarray], count: int, first_id: int) -> list[int]:
    chosen = [first_id]
    first = vectors[first_id]
    azimuth = math.atan2(first[1], first[0])
    elevation = math.atan2(first[2], np.linalg.norm(first[:2]))
    for delta in (90, 180, 270, 45)[:count - 1]:
        target = np.array([
            math.cos(elevation) * math.cos(azimuth + math.radians(delta)),
            math.cos(elevation) * math.sin(azimuth + math.radians(delta)),
            math.sin(elevation),
        ])
        eligible = [i for i in sorted(vectors) if i not in HELDOUT_IDS and i not in chosen]
        chosen.append(max(eligible, key=lambda i: float(vectors[i] @ target)))
    return chosen


def select_guided(poses: dict[int, np.ndarray], count: int, first_id: int) -> list[int]:
    chosen = [first_id]
    for _ in range(count - 1):
        eligible = [i for i in sorted(poses) if i not in HELDOUT_IDS and i not in chosen]
        candidates = np.stack([poses[i][:3, 3] for i in eligible])
        selected = np.stack([poses[i][:3, 3] for i in chosen])
        advice = recommend_next_view(selected, np.zeros(3), candidate_centers=candidates)
        if advice["status"] != "ok":
            raise RuntimeError(f"No guided candidate after {chosen}: {advice}")
        chosen.append(eligible[advice["candidate_index"]])
    return chosen


def project(points: np.ndarray, pose: np.ndarray, focal: float, size: int):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = -camera[:, 2]
    safe = np.maximum(depth, 1e-6)
    x = np.rint(focal * camera[:, 0] / safe + size / 2).astype(np.int32)
    y = np.rint(-focal * camera[:, 1] / safe + size / 2).astype(np.int32)
    valid = (depth > 0) & (x >= 0) & (x < size) & (y >= 0) & (y < size)
    return x, y, valid


def load_mask(scene: str, frame_id: int, size: int) -> np.ndarray:
    image = cv2.imread(str(fetch(scene, f"train/r_{frame_id}.png")), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Expected RGBA input for {scene} frame {frame_id}")
    alpha = image[:, :, 3]
    if alpha.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Benchmark image resolution changed")
    if size != IMAGE_SIZE:
        alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
    return alpha > 127


def carve_hull(
    scene: str, poses: dict[int, np.ndarray], focal: float, chosen: list[int], grid: np.ndarray,
) -> np.ndarray:
    occupied = np.ones(len(grid), dtype=bool)
    for frame_id in chosen:
        mask = load_mask(scene, frame_id, INPUT_SIZE)
        x, y, valid = project(grid, poses[frame_id], focal * INPUT_SIZE / IMAGE_SIZE, INPUT_SIZE)
        inside = np.zeros(len(grid), dtype=bool)
        inside[valid] = mask[y[valid], x[valid]]
        occupied &= inside
    return grid[occupied]


def opencv_world_to_camera(pose: np.ndarray) -> np.ndarray:
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.linalg.inv(pose @ flip)[:3, :]


def select_coverage(
    scene: str, poses: dict[int, np.ndarray], vectors: dict[int, np.ndarray],
    focal: float, first_two: list[int], grid: np.ndarray,
) -> list[int]:
    """Choose views exposing the most currently unseen visual-hull samples.

    The candidate's *image* and alpha mask are never inspected before choice;
    its camera pose is oracle metadata used only in this policy simulation.
    """
    chosen = first_two.copy()
    k = np.array([
        [focal * COVERAGE_SIZE / IMAGE_SIZE, 0, COVERAGE_SIZE / 2],
        [0, focal * COVERAGE_SIZE / IMAGE_SIZE, COVERAGE_SIZE / 2],
        [0, 0, 1],
    ])
    for _ in range(3):
        hull = carve_hull(scene, poses, focal, chosen, grid)
        if not len(hull):
            raise RuntimeError(f"Empty partial hull for {scene} after {chosen}")
        selected_cameras = np.stack([opencv_world_to_camera(poses[i]) for i in chosen])
        selected_masks = [load_mask(scene, i, COVERAGE_SIZE) for i in chosen]
        observed = point_view_support(
            hull, selected_cameras, np.repeat(k[None, :, :], len(chosen), axis=0), selected_masks
        ).any(axis=1)
        eligible = [i for i in sorted(poses) if i not in HELDOUT_IDS and i not in chosen]
        best = None
        for frame_id in eligible:
            nearest = math.degrees(math.acos(float(np.clip(max(vectors[i] @ vectors[frame_id] for i in chosen), -1, 1))))
            if not 20 <= nearest <= 100:
                continue
            candidate_camera = opencv_world_to_camera(poses[frame_id])[None, :, :]
            visible = point_view_support(hull, candidate_camera, k[None, :, :],
                                         [np.ones((COVERAGE_SIZE, COVERAGE_SIZE), dtype=bool)])[:, 0]
            overlap = int(np.count_nonzero(visible & observed))
            total = int(np.count_nonzero(visible))
            if total == 0 or overlap / total < 0.10:
                continue
            new = int(np.count_nonzero(visible & ~observed))
            choice = (new, -frame_id, frame_id)
            if best is None or choice > best:
                best = choice
        if best is None:
            raise RuntimeError(f"No coverage candidate for {scene} after {chosen}")
        chosen.append(best[2])
        print(f"{scene} coverage choice {chosen[-1]}: {best[0]} new hull points", flush=True)
    return chosen


def score_selection(
    scene: str, poses: dict[int, np.ndarray], focal: float, chosen: list[int],
    references: dict[int, np.ndarray], grid: np.ndarray,
) -> dict:
    hull = carve_hull(scene, poses, focal, chosen, grid)
    if not len(hull):
        return {"selected_ids": chosen, "status": "empty_hull", "mean_iou": None}
    kernel = np.ones((SPLAT_SIZE, SPLAT_SIZE), dtype=np.uint8)
    scores = {}
    for frame_id in HELDOUT_IDS:
        x, y, valid = project(hull, poses[frame_id], focal, IMAGE_SIZE)
        rendered = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        rendered[y[valid], x[valid]] = 255
        rendered = cv2.dilate(rendered, kernel) > 0
        reference = references[frame_id]
        union = np.logical_or(reference, rendered).sum()
        scores[str(frame_id)] = round(
            float(np.logical_and(reference, rendered).sum() / union) if union else 1.0, 5
        )
    return {
        "selected_ids": chosen,
        "status": "ok",
        "surviving_voxels": int(len(hull)),
        "mean_iou": round(float(np.mean(list(scores.values()))), 5),
        "heldout_iou": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    args = parser.parse_args()
    axis = np.linspace(-1.5, 1.5, GRID_SIZE, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    report = {
        "dataset_source": "rishitdagli/nerf-gs-datasets",
        "dataset_commit": DATA_COMMIT,
        "development_scenes": list(DEVELOPMENT_SCENES),
        "evaluation_scenes": list(EVALUATION_SCENES),
        "selection": "shared first frame nearest azimuth 0/elevation 20; fixed orbit, angular novelty, or predicted-hull coverage using oracle candidate centers",
        "heldout_ids": list(HELDOUT_IDS),
        "grid_size": GRID_SIZE,
        "input_mask_size": INPUT_SIZE,
        "render_size": IMAGE_SIZE,
        "splat_size": SPLAT_SIZE,
        "caveat": "Oracle camera poses and alpha masks isolate view selection. These are synthetic scenes, not a real-photo or accurate-mesh result.",
        "scenes": {},
    }
    for scene in args.scenes:
        metadata = json.loads(fetch(scene, "transforms_train.json").read_text(encoding="utf-8"))
        poses = {
            int(Path(frame["file_path"]).name.split("_")[-1]): np.asarray(frame["transform_matrix"], dtype=np.float64)
            for frame in metadata["frames"]
        }
        if any(i not in poses for i in HELDOUT_IDS):
            raise ValueError(f"Dataset split changed for {scene}")
        vectors = directions(poses)
        first_id = select_start(vectors)
        focal = IMAGE_SIZE / (2 * math.tan(metadata["camera_angle_x"] / 2))
        fixed = select_fixed(vectors, 5, first_id)
        angular = select_guided(poses, 5, first_id)
        coverage = select_coverage(scene, poses, vectors, focal, fixed[:2], grid)
        selections = {
            "fixed_4": fixed[:4],
            "angular_4": angular[:4],
            "coverage_4": coverage[:4],
            "fixed_5": fixed,
            "angular_5": angular,
            "coverage_5": coverage,
        }
        for selected in selections.values():
            for frame_id in selected:
                fetch(scene, f"train/r_{frame_id}.png")
        references = {frame_id: load_mask(scene, frame_id, IMAGE_SIZE) for frame_id in HELDOUT_IDS}
        report["scenes"][scene] = {}
        for label, selected in selections.items():
            result = score_selection(scene, poses, focal, selected, references, grid)
            report["scenes"][scene][label] = result
            print(f"{scene} {label}: {result['mean_iou']}", flush=True)
        output = ROOT / "results" / "view_guidance_policy"
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({scene: {key: row["mean_iou"] for key, row in cases.items()}
                      for scene, cases in report["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
