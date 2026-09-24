"""Prepare a private camera-centered crop ablation from four frozen NAVI inputs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.navi_preprocess import cropped_intrinsics  # noqa: E402

DATASET_ID = "hasnatkhan010/veriview3d-navi-rhino-principal-crop-v1"
SIZE = 512
MARGIN = 1.2


def principal_crop(mask: np.ndarray, margin: float = MARGIN) -> tuple[int, int, int]:
    """Smallest principal-point-centered square with frozen mask margin."""
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("Expected a nonempty two-dimensional mask")
    height, width = mask.shape
    yy, xx = np.nonzero(mask)
    cx, cy = width / 2, height / 2
    radius = max(
        abs(float(xx.min()) - cx), abs(float(xx.max() + 1) - cx),
        abs(float(yy.min()) - cy), abs(float(yy.max() + 1) - cy),
    )
    side = min(min(width, height), math.ceil(2 * radius * margin))
    left, top = round(cx - side / 2), round(cy - side / 2)
    if left < 0 or top < 0 or left + side > width or top + side > height:
        raise ValueError("Principal crop extends beyond image bounds")
    if xx.min() < left or xx.max() >= left + side or yy.min() < top or yy.max() >= top + side:
        raise ValueError("Principal crop cuts off foreground")
    return left, top, side


def main() -> None:
    benchmark = json.loads((ROOT / "benchmarks" / "navi_rhino_v1.json").read_text(encoding="utf-8"))
    source = ROOT / "data" / "navi_rhino" / benchmark["scene"]
    output = ROOT / "data" / "navi_rhino" / "principal_crop_upload"
    rows = json.loads((source / "annotations.json").read_text(encoding="utf-8"))
    by_id = {int(Path(row["filename"]).stem): row for row in rows}
    baseline = json.loads((ROOT / "data" / "navi_rhino" / "processed_v1" / "manifest.json").read_text(encoding="utf-8"))
    baseline_by_id = {row["frame_id"]: row for row in baseline["frames"]}
    if baseline["input_ids"] != benchmark["input_ids"] or baseline["heldout_ids"] != benchmark["heldout_ids"]:
        raise ValueError("Existing NAVI manifest differs from frozen split")
    prepared = []
    for frame_id in benchmark["input_ids"]:
        row = by_id[frame_id]
        image_path = source / "images" / row["filename"]
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        mask = np.asarray(Image.open(source / "masks" / f"{frame_id:03}.png")) > 0
        width, height = image.size
        if mask.shape != (height, width) or row["image_size"] != [height, width]:
            raise ValueError(f"Source dimensions disagree for {frame_id}")
        left, top, side = principal_crop(mask)
        box = (left, top, left + side, top + side)
        rgb = image.crop(box).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        alpha = Image.fromarray((mask.astype(np.uint8) * 255)).crop(box).resize(
            (SIZE, SIZE), Image.Resampling.NEAREST,
        )
        rgb.putalpha(alpha)
        output.mkdir(parents=True, exist_ok=True)
        rgb.save(output / f"principal_{frame_id:03}.png")
        k = cropped_intrinsics(row["camera"]["focal_length"], width, height, left, top, side, SIZE)
        if not np.allclose(k[:2, 2], [SIZE / 2, SIZE / 2], atol=0.2):
            raise ValueError("Crop did not center the annotated principal point")
        prepared.append({
            "frame_id": frame_id,
            "source_jpg_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "crop_left_top_side": [left, top, side],
            "intrinsic_px": k.tolist(),
            "foreground_fraction": round(float(np.asarray(alpha).mean() / 255), 6),
            "world_to_camera_opencv": baseline_by_id[frame_id]["world_to_camera_opencv"],
        })
    manifest = {
        "dataset": benchmark["dataset"],
        "object_id": benchmark["object_id"],
        "scene": benchmark["scene"],
        "input_ids": benchmark["input_ids"],
        "reserved_heldout_ids": benchmark["heldout_ids"],
        "output_size": SIZE,
        "principal_crop_margin": MARGIN,
        "frames": prepared,
        "caveat": "Oracle input masks and annotated principal points define the diagnostic crops; no held-out frame is accessed.",
    }
    (output / "camera_crop_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Rhino Principal Crop",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only four frozen NAVI v1.0 rhino input crops; no held-out photos. Dataset redistribution rights not asserted.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_id": DATASET_ID, "frames": [
        {key: row[key] for key in ("frame_id", "crop_left_top_side", "foreground_fraction")}
        for row in prepared
    ]}, indent=2))


if __name__ == "__main__":
    main()
