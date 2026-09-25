"""Create private 512-pixel crops for a frozen second NAVI object split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.navi_preprocess import (  # noqa: E402
    cropped_intrinsics, quaternion_to_rotation, square_crop_bounds,
)

BASE = ROOT / "data" / "navi_second"
SPEC = ROOT / "benchmarks" / "navi_second_v1.json"
OUTPUT = BASE / "processed_v1"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    fetch = json.loads((BASE / "fetch_report.json").read_text(encoding="utf-8"))
    if (spec["source"] != fetch["source_url"] or spec["object_id"] != fetch["object_id"] or
            spec["scene"] != fetch["scene"]):
        raise ValueError("Frozen second-object source differs from fetched scene")
    source = BASE / spec["object_id"] / spec["scene"]
    annotation_bytes = (source / "annotations.json").read_bytes()
    if hashlib.sha256(annotation_bytes).hexdigest() != spec["annotation_sha256"]:
        raise ValueError("Frozen annotation checksum differs")
    rows = json.loads(annotation_bytes)
    by_id = {int(Path(row["filename"]).stem): row for row in rows}
    ids = spec["input_ids"] + spec["heldout_ids"]
    if len(ids) != len(set(ids)) or any(frame_id not in by_id for frame_id in ids):
        raise ValueError("Invalid frozen second-object split")
    size = spec["crop"]["output_size"]
    side_scale = spec["crop"]["side_scale"]
    prepared = []
    for frame_id in ids:
        row = by_id[frame_id]
        source_jpg = source / "images" / row["filename"]
        source_mask = source / "masks" / f"{frame_id:03}.png"
        image = ImageOps.exif_transpose(Image.open(source_jpg)).convert("RGB")
        mask = np.asarray(Image.open(source_mask)) > 0
        width, height = image.size
        if [height, width] != row["image_size"] or mask.shape != (height, width):
            raise ValueError(f"Image/mask/annotation size mismatch for {frame_id}")
        left, top, side = square_crop_bounds(mask, side_scale)
        box = (left, top, left + side, top + side)
        rgb = image.crop(box).resize((size, size), Image.Resampling.LANCZOS)
        alpha = Image.fromarray(mask.astype(np.uint8) * 255).crop(box).resize(
            (size, size), Image.Resampling.NEAREST)
        for folder, result in (("rgb", rgb), ("mask", alpha)):
            target = OUTPUT / folder / f"{frame_id:03}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            result.save(target)
        rotation = quaternion_to_rotation(row["camera"]["q"])
        world_to_camera = np.eye(4, dtype=np.float64)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = row["camera"]["t"]
        intrinsic = cropped_intrinsics(row["camera"]["focal_length"], width, height,
                                       left, top, side, size)
        prepared.append({
            "frame_id": frame_id, "source_split": row["split"],
            "source_jpg_sha256": hashlib.sha256(source_jpg.read_bytes()).hexdigest(),
            "source_mask_sha256": hashlib.sha256(source_mask.read_bytes()).hexdigest(),
            "crop_left_top_side": [left, top, side],
            "foreground_fraction": round(float(np.asarray(alpha).mean() / 255), 6),
            "world_to_camera_opencv": world_to_camera.tolist(),
            "intrinsic_px": intrinsic.tolist(),
        })
    manifest = {"source": spec["source"], "object_id": spec["object_id"],
                "scene": spec["scene"], "annotation_sha256": spec["annotation_sha256"],
                "input_ids": spec["input_ids"], "heldout_ids": spec["heldout_ids"],
                "output_size": size, "oracle_mask_crop": True, "frames": prepared}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
