"""Score frozen second NAVI object's annotated and VGGT four-mask hulls."""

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
from evaluate_navi_hull import carve, project  # noqa: E402

SPEC = ROOT / "benchmarks" / "navi_second_v1.json"
DATA = ROOT / "data" / "navi_second" / "processed_v1"
CAMERA = ROOT / "results" / "navi_second" / "gpu_v1" / "navi_second_vggt_report.json"
OUTPUT = ROOT / "results" / "navi_second" / "hull_v1"
SIZE = 512
VGGT_SIZE = 518
RESOLUTION = 128


def annotated_camera(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    view = np.asarray(frame["world_to_camera_opencv"], dtype=np.float64).copy()
    view[:3, 3] /= 100.0
    intrinsic = np.asarray(frame["intrinsic_px"], dtype=np.float64)
    return view, intrinsic


def mask(frame_id: int, size: int = SIZE) -> np.ndarray:
    image = cv2.imread(str(DATA / "mask" / f"{frame_id:03}.png"), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (SIZE, SIZE):
        raise ValueError(f"Missing frozen NAVI mask for {frame_id}")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST) > 127


def evaluate(hull: np.ndarray, ids: list[int], by_id: dict, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    scores = []
    for frame_id in ids:
        view, intrinsic = annotated_camera(by_id[frame_id])
        x, y, valid = project(hull, view, intrinsic, SIZE)
        image = np.zeros((SIZE, SIZE), dtype=np.uint8)
        image[y[valid], x[valid]] = 255
        rendered = cv2.dilate(image, np.ones((5, 5), dtype=np.uint8)) > 0
        reference = mask(frame_id)
        union = np.logical_or(reference, rendered).sum()
        iou = float(np.logical_and(reference, rendered).sum() / union) if union else 1.0
        scores.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5)})
        overlay = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        overlay[np.logical_and(reference, rendered)] = (110, 190, 110)
        overlay[np.logical_and(~reference, rendered)] = (40, 40, 230)
        overlay[np.logical_and(reference, ~rendered)] = (230, 100, 40)
        cv2.imwrite(str(destination / f"r_{frame_id:03}_overlay.png"), overlay)
    return {"surviving_voxels": len(hull),
            "mean_silhouette_iou": round(float(np.mean([row["silhouette_iou"] for row in scores])), 5),
            "per_view": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-focal-scale", type=float,
                        choices=(0.9, 1.0, 1.1),
                        help="post hoc NAVI annotated input focal times this predeclared factor")
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    camera = json.loads(CAMERA.read_text(encoding="utf-8"))
    if args.oracle_focal_scale is not None:
        focal_spec = json.loads((ROOT / "benchmarks" / "navi_paperweight_focal_v1.json").read_text(encoding="utf-8"))
        if (focal_spec["object_id"] != spec["object_id"] or focal_spec["scene"] != spec["scene"] or
                focal_spec["annotation_sha256"] != spec["annotation_sha256"] or
                focal_spec["input_ids"] != spec["input_ids"] or
                focal_spec["heldout_ids"] != spec["heldout_ids"]):
            raise ValueError("Oracle-focal protocol differs from parent benchmark")
        output = OUTPUT.parent / f"hull_oracle_focal_{args.oracle_focal_scale:g}".replace(".", "p")
    else:
        output = OUTPUT
    if (manifest["source"] != spec["source"] or manifest["object_id"] != spec["object_id"] or
            manifest["scene"] != spec["scene"] or manifest["annotation_sha256"] != spec["annotation_sha256"] or
            camera["overall_status"] != "ok" or camera["heldout_images_used"] or
            camera["model"] != spec["camera_model"] or
            camera["vggt_source_commit"] != spec["vggt_source_commit"] or
            camera["object_id"] != spec["object_id"] or camera["scene"] != spec["scene"] or
            camera["annotation_sha256"] != spec["annotation_sha256"] or
            manifest["input_ids"] != spec["input_ids"] or camera["input_ids"] != spec["input_ids"] or
            manifest["heldout_ids"] != spec["heldout_ids"] or camera["reserved_heldout_ids"] != spec["heldout_ids"]):
        raise ValueError("Second-object source, split or no-heldout promise differs")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    axis = np.linspace(-1.5, 1.5, RESOLUTION, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    target = [annotated_camera(by_id[frame_id]) for frame_id in spec["input_ids"]]
    target_centers = camera_centers(np.stack([view for view, _ in target]))
    oracle_inputs = [(view, intrinsic, mask(frame_id)) for frame_id, (view, intrinsic) in
                     zip(spec["input_ids"], target)]
    known_hull = carve(grid, oracle_inputs, None)
    predicted = np.asarray(camera["predicted_world_to_camera_opencv"], dtype=np.float64)
    intrinsics = np.asarray(camera["predicted_intrinsics_px"], dtype=np.float64)
    if predicted.shape != (4, 3, 4) or intrinsics.shape != (4, 3, 3):
        raise ValueError("Unexpected VGGT camera shapes")
    predicted_mean_fx = round(float(intrinsics[:, 0, 0].mean()), 3)
    annotated_mean_fx = round(float(np.mean([intrinsic[0, 0] for _, intrinsic in target]) * VGGT_SIZE / SIZE), 3)
    if args.oracle_focal_scale is not None:
        for index, (_, intrinsic) in enumerate(target):
            intrinsics[index, 0, 0] = intrinsic[0, 0] * VGGT_SIZE / SIZE * args.oracle_focal_scale
            intrinsics[index, 1, 1] = intrinsic[1, 1] * VGGT_SIZE / SIZE * args.oracle_focal_scale
    alignment = fit_similarity(camera_centers(predicted), target_centers)
    scale, rotation, pm, tm = alignment
    aligned = scale * (camera_centers(predicted) - pm) @ rotation + tm
    radius = float(np.sqrt(np.mean(np.sum((target_centers - tm) ** 2, axis=1))))
    rms = float(np.sqrt(np.mean(np.sum((aligned - target_centers) ** 2, axis=1))) / radius)
    predicted_forward = np.stack([view[:3, :3].T @ [0, 0, 1] for view in predicted])
    target_forward = np.stack([view[:3, :3].T @ [0, 0, 1] for view, _ in target])
    error = float(np.degrees(np.arccos(np.clip(np.sum((predicted_forward @ rotation) * target_forward, axis=1), -1, 1))).mean())
    if abs(rms - camera["input_center_normalized_rms"]) > 1e-5 or abs(error - camera["mean_input_forward_error_degrees"]) > 0.001:
        raise ValueError("Input camera alignment diagnostics did not reproduce")
    estimated_inputs = [(predicted[index], intrinsics[index], mask(frame_id, VGGT_SIZE))
                        for index, frame_id in enumerate(spec["input_ids"])]
    estimated_hull = carve(grid, estimated_inputs, alignment)
    if not len(known_hull) or not len(estimated_hull):
        raise ValueError("One four-mask hull is empty")
    known = evaluate(known_hull, spec["heldout_ids"], by_id, output / "annotated")
    estimated = evaluate(estimated_hull, spec["heldout_ids"], by_id, output / "estimated")
    deltas = {str(a["frame_id"]): round(b["silhouette_iou"] - a["silhouette_iou"], 5)
              for a, b in zip(known["per_view"], estimated["per_view"])}
    report = {"source": spec["source"], "object_id": spec["object_id"], "scene": spec["scene"],
              "input_ids": spec["input_ids"], "heldout_ids": spec["heldout_ids"],
              "grid_resolution": RESOLUTION, "grid_bounds_each_axis": [-1.5, 1.5],
              "input_oracle_masks": True, "input_oracle_center_alignment": True,
              "oracle_focal_scale": args.oracle_focal_scale,
              "input_focal_source": "NAVI annotated focal scaled" if args.oracle_focal_scale is not None else "VGGT estimate",
              "predicted_mean_fx_px_518": predicted_mean_fx,
              "annotated_mean_fx_px_518": annotated_mean_fx,
              "heldout_images_used_for_fitting": False,
              "input_center_normalized_rms": round(rms, 5),
              "mean_input_forward_error_degrees": round(error, 3),
              "annotated": known, "estimated": estimated,
              "estimated_minus_annotated_mean_iou": round(estimated["mean_silhouette_iou"] - known["mean_silhouette_iou"], 5),
              "estimated_minus_annotated_per_view": deltas,
              "estimated_views_improved": sum(value > 0 for value in deltas.values())}
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
