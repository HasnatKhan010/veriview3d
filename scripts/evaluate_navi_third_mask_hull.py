"""Compare third-object four-mask hulls under the same annotated cameras."""

import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.navi_preprocess import quaternion_to_rotation  # noqa: E402
from evaluate_navi_hull import carve, project  # noqa: E402

SPEC = ROOT / "benchmarks" / "navi_third_mask_hull_v1.json"
SPLIT = ROOT / "benchmarks" / "navi_third_split_v1.json"
EVIDENCE = ROOT / "evidence" / "navi_third_foreground_2026-09-25.json"
GPU = ROOT / "results" / "navi_third" / "foreground_gpu_v1"
OUT = ROOT / "results" / "navi_third" / "mask_hull_v1"
SIZE = 512


def camera(row: dict) -> tuple[np.ndarray, np.ndarray]:
    height, width = row["image_size"]
    resized_w = SIZE if width >= height else round(width * SIZE / height)
    resized_h = SIZE if height >= width else round(height * SIZE / width)
    pad_x = (SIZE - resized_w) // 2
    pad_y = (SIZE - resized_h) // 2
    sx, sy = resized_w / width, resized_h / height
    focal = row["camera"]["focal_length"]
    k = np.array([[focal * sx, 0, width / 2 * sx + pad_x],
                  [0, focal * sy, height / 2 * sy + pad_y],
                  [0, 0, 1]], dtype=np.float64)
    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = quaternion_to_rotation(row["camera"]["q"])
    view[:3, 3] = np.asarray(row["camera"]["t"], dtype=np.float64) / 100.0
    return view, k


def letterbox_mask(path: Path, source_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != source_size:
            raise ValueError(f"Mask dimensions differ: {path.name}")
        binary = Image.fromarray((np.asarray(image) > 0).astype(np.uint8) * 255)
    width, height = source_size
    resized_w = SIZE if width >= height else round(width * SIZE / height)
    resized_h = SIZE if height >= width else round(height * SIZE / width)
    resized = np.asarray(binary.resize((resized_w, resized_h), Image.Resampling.NEAREST)) > 0
    canvas = np.zeros((SIZE, SIZE), dtype=bool)
    left, top = (SIZE - resized_w) // 2, (SIZE - resized_h) // 2
    canvas[top:top + resized_h, left:left + resized_w] = resized
    return canvas


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    source = ROOT / "data" / "navi_third" / split["object_id"] / split["scene"]
    annotation_bytes = (source / "annotations.json").read_bytes()
    run_path = GPU / "capture_foreground_report.json"
    if (hashlib.sha256(annotation_bytes).hexdigest() != split["annotation_sha256"] or
            hashlib.sha256(run_path.read_bytes()).hexdigest() != evidence["gpu_report_sha256"] or
            spec["grid_resolution"] != 128 or spec["grid_bounds_each_axis"] != [-1.5, 1.5] or
            len(split["input_ids"]) != 4 or len(split["heldout_ids"]) != 8):
        raise ValueError("Frozen split, masks or hull protocol differ")
    by_id = {int(Path(row["filename"]).stem): row for row in json.loads(annotation_bytes)}
    axis = np.linspace(*spec["grid_bounds_each_axis"], spec["grid_resolution"], dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    predictions = {}
    for index, frame_id in enumerate(split["input_ids"], 1):
        row = evidence["photos"][index - 1]
        if row["photo"] != index:
            raise ValueError("Frozen segmentation order differs")
        path = GPU / f"photo_{index}_mask.png"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"Frozen predicted mask {index} changed")
        predictions[frame_id] = path

    variants = {}
    for variant in spec["variants"]:
        inputs = []
        for frame_id in split["input_ids"]:
            row = by_id[frame_id]
            height, width = row["image_size"]
            path = (source / "masks" / f"{frame_id:03}.png" if variant == "annotated_input_masks"
                    else predictions[frame_id])
            inputs.append((*camera(row), letterbox_mask(path, (width, height))))
        hull = carve(grid, inputs, None)
        scores = []
        for frame_id in split["heldout_ids"]:
            row = by_id[frame_id]
            view, k = camera(row)
            projection = np.zeros((SIZE, SIZE), dtype=np.uint8)
            if len(hull):
                x, y, valid = project(hull, view, k, SIZE)
                projection[y[valid], x[valid]] = 255
            rendered = cv2.dilate(projection, np.ones((5, 5), dtype=np.uint8)) > 0
            mask_path = source / "masks" / f"{frame_id:03}.png"
            height, width = row["image_size"]
            reference = letterbox_mask(mask_path, (width, height))
            union = int(np.count_nonzero(reference | rendered))
            iou = float(np.count_nonzero(reference & rendered) / union) if union else 1.0
            scores.append({"frame_id": frame_id, "silhouette_iou": round(iou, 5),
                           "reference_mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest()})
        variants[variant] = {"surviving_voxels": int(len(hull)), "empty_hull": not bool(len(hull)),
                             "mean_iou": round(float(np.mean([row["silhouette_iou"] for row in scores])), 5),
                             "per_view": scores}
    annotated = variants["annotated_input_masks"]
    predicted = variants["sam2_box_input_masks"]
    result = {"protocol": "benchmarks/navi_third_mask_hull_v1.json",
              "object_id": split["object_id"], "input_ids": split["input_ids"],
              "heldout_ids": split["heldout_ids"], "segmentation_gpu_report_sha256": evidence["gpu_report_sha256"],
              "annotated_cameras_for_both_variants": True, "oracle_masks_for_crop": False,
              "variants": variants,
              "predicted_minus_annotated_mean_iou": round(predicted["mean_iou"] - annotated["mean_iou"], 5),
              "scope": spec["scope"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
