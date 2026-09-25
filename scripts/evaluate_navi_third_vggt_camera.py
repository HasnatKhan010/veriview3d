"""Compare frozen third-object SAM2 hulls with annotated and RGB-estimated cameras."""

import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_hull import carve, project  # noqa: E402
from evaluate_navi_points import camera_centers, fit_similarity  # noqa: E402
from evaluate_navi_third_mask_hull import camera, letterbox_mask  # noqa: E402

SPLIT = ROOT / "benchmarks" / "navi_third_split_v1.json"
PROTOCOL = ROOT / "benchmarks" / "navi_third_vggt_camera_v1.json"
FORE = ROOT / "evidence" / "navi_third_foreground_2026-09-25.json"
PREVIOUS = ROOT / "evidence" / "navi_third_mask_hull_2026-09-25.json"
GPU = ROOT / "results" / "navi_third" / "vggt_gpu_v1" / "navi_third_vggt_report.json"
MASKS = ROOT / "results" / "navi_third" / "foreground_gpu_v1"
OUTPUT = ROOT / "results" / "navi_third" / "vggt_camera_hull_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(hull: np.ndarray, heldout_ids: list[int], by_id: dict, source: Path) -> dict:
    values = []
    for frame_id in heldout_ids:
        row = by_id[frame_id]
        view, k = camera(row)
        rendered = np.zeros((512, 512), dtype=np.uint8)
        if len(hull):
            x, y, valid = project(hull, view, k, 512)
            rendered[y[valid], x[valid]] = 255
        rendered = cv2.dilate(rendered, np.ones((5, 5), dtype=np.uint8)) > 0
        height, width = row["image_size"]
        mask_path = source / "masks" / f"{frame_id:03}.png"
        reference = letterbox_mask(mask_path, (width, height))
        union = np.count_nonzero(rendered | reference)
        iou = float(np.count_nonzero(rendered & reference) / union) if union else 1.0
        values.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5),
                       "reference_mask_sha256": sha(mask_path)})
    return {"surviving_voxels": int(len(hull)), "empty_hull": not bool(len(hull)),
            "mean_iou": round(float(np.mean([row["silhouette_iou"] for row in values])), 5),
            "per_view": values}


def main() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    foreground = json.loads(FORE.read_text(encoding="utf-8"))
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    gpu = json.loads(GPU.read_text(encoding="utf-8"))
    upload = ROOT / "data" / "navi_third_vggt_upload" / "manifest.json"
    if (protocol["four_input_ids"] != split["input_ids"] or
            protocol["eight_heldout_ids"] != split["heldout_ids"] or
            gpu["input_ids"] != split["input_ids"] or gpu["reserved_heldout_ids"] != split["heldout_ids"] or
            gpu["annotation_sha256"] != split["annotation_sha256"] or
            gpu["vggt_source_commit"] != protocol["vggt_source_commit"] or
            gpu["model"] != protocol["camera_model"] or gpu["heldout_images_used"] or
            gpu["annotated_cameras_used"] or gpu["input_manifest_sha256"] != sha(upload) or
            gpu["model_input_shape"][-2:] != [518, 518] or
            protocol["grid_resolution"] != 128 or protocol["heldout_raster_dilation"] != 5):
        raise ValueError("Frozen third-object camera protocol or GPU provenance differs")
    source = ROOT / "data" / "navi_third" / split["object_id"] / split["scene"]
    annotations = source / "annotations.json"
    if sha(annotations) != split["annotation_sha256"]:
        raise ValueError("Third-object annotations differ")
    by_id = {int(Path(row["filename"]).stem): row for row in json.loads(annotations.read_text(encoding="utf-8"))}
    annotated = []
    predicted_masks = []
    for index, frame_id in enumerate(split["input_ids"], 1):
        row = by_id[frame_id]
        height, width = row["image_size"]
        path = MASKS / f"photo_{index}_mask.png"
        if (foreground["photos"][index - 1]["photo"] != index or
                sha(path) != foreground["photos"][index - 1]["mask_sha256"]):
            raise ValueError(f"Frozen SAM2 mask {index} differs")
        m = letterbox_mask(path, (width, height))
        annotated.append((*camera(row), m))
        predicted_masks.append(cv2.resize(m.astype(np.uint8), (518, 518),
                                          interpolation=cv2.INTER_NEAREST) > 0)
    predicted_views = np.asarray(gpu["predicted_world_to_camera_opencv"], dtype=np.float64)
    predicted_k = np.asarray(gpu["predicted_intrinsics_px"], dtype=np.float64)
    if predicted_views.shape != (4, 3, 4) or predicted_k.shape != (4, 3, 3) or not np.isfinite(predicted_views).all() or not np.isfinite(predicted_k).all():
        raise ValueError("Invalid VGGT camera arrays")
    target_views = np.stack([row[0] for row in annotated])
    target_centers = camera_centers(target_views)
    predicted_centers = camera_centers(predicted_views)
    alignment = fit_similarity(predicted_centers, target_centers)
    scale, rotation, pm, tm = alignment
    aligned = scale * (predicted_centers - pm) @ rotation + tm
    radius = np.sqrt(np.mean(np.sum((target_centers - tm) ** 2, axis=1)))
    rms = float(np.sqrt(np.mean(np.sum((aligned - target_centers) ** 2, axis=1))) / radius)
    predicted_forward = np.stack([row[:3, :3].T @ [0, 0, 1] for row in predicted_views])
    target_forward = np.stack([row[:3, :3].T @ [0, 0, 1] for row in target_views])
    direction_error = np.degrees(np.arccos(np.clip(np.sum((predicted_forward @ rotation) * target_forward, axis=1), -1, 1)))
    axis = np.linspace(-1.5, 1.5, 128, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    reference_hull = carve(grid, annotated, None)
    estimated_hull = carve(grid, [(predicted_views[i], predicted_k[i], predicted_masks[i]) for i in range(4)], alignment)
    reference = score(reference_hull, split["heldout_ids"], by_id, source)
    estimated = score(estimated_hull, split["heldout_ids"], by_id, source)
    previous_reference = previous["variants"]["sam2_box_input_masks"]
    if reference != previous_reference:
        raise ValueError("Annotated-camera control does not reproduce frozen mask-hull result")
    deltas = {str(a["frame_id"]): round(b["silhouette_iou"] - a["silhouette_iou"], 5)
              for a, b in zip(reference["per_view"], estimated["per_view"])}
    result = {"protocol": "benchmarks/navi_third_vggt_camera_v1.json",
              "gpu_report_sha256": sha(GPU), "input_manifest_sha256": sha(upload),
              "input_ids": split["input_ids"], "heldout_ids": split["heldout_ids"],
              "gpu_rgb_only": True, "oracle_input_center_alignment": True,
              "input_center_normalized_rms": round(rms, 5),
              "mean_input_forward_error_degrees": round(float(direction_error.mean()), 3),
              "per_input_forward_error_degrees": [round(float(x), 3) for x in direction_error],
              "predicted_mean_fx_px_518": round(float(predicted_k[:, 0, 0].mean()), 3),
              "annotated_mean_fx_px_518": round(float(np.mean([row[1][0, 0] for row in annotated]) * 518 / 512), 3),
              "annotated_camera_control": reference, "estimated_camera": estimated,
              "estimated_minus_annotated_mean_iou": round(estimated["mean_iou"] - reference["mean_iou"], 5),
              "estimated_minus_annotated_per_view": deltas,
              "estimated_views_improved": sum(x > 0 for x in deltas.values()),
              "scope": protocol["scope"]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
