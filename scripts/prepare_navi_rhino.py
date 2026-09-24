"""Create crop-corrected, privately stored NAVI rhino benchmark inputs."""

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
    cropped_intrinsics,
    quaternion_to_rotation,
    square_crop_bounds,
)


def main() -> None:
    benchmark = json.loads((ROOT / "benchmarks" / "navi_rhino_v1.json").read_text())
    source = ROOT / "data" / "navi_rhino" / benchmark["scene"]
    output = ROOT / "data" / "navi_rhino" / "processed_v1"
    rows = json.loads((source / "annotations.json").read_text())
    by_id = {int(Path(row["filename"]).stem): row for row in rows}
    frame_ids = benchmark["input_ids"] + benchmark["heldout_ids"]
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Input and held-out frame IDs overlap")
    if any(frame_id not in by_id for frame_id in frame_ids):
        raise ValueError("Split contains a missing NAVI frame")

    size = benchmark["crop"]["output_size"]
    prepared = []
    for frame_id in frame_ids:
        row = by_id[frame_id]
        name = f"{frame_id:03}.png"
        image_path = source / "images" / row["filename"]
        mask_path = source / "masks" / name
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        mask = np.asarray(Image.open(mask_path)) > 0
        width, height = image.size
        if [height, width] != row["image_size"] or mask.shape != (height, width):
            raise ValueError(f"Image, mask and annotation sizes disagree for {frame_id}")
        left, top, side = square_crop_bounds(mask, benchmark["crop"]["side_scale"])
        box = (left, top, left + side, top + side)
        rgb = image.crop(box).resize((size, size), Image.Resampling.LANCZOS)
        alpha = Image.fromarray((mask.astype(np.uint8) * 255)).crop(box).resize(
            (size, size), Image.Resampling.NEAREST,
        )
        rgba = rgb.copy()
        rgba.putalpha(alpha)
        white = Image.new("RGB", (size, size), "white")
        white.paste(rgb, mask=alpha)
        for folder, result in (("rgb", rgb), ("mask", alpha), ("rgba", rgba), ("white", white)):
            destination = output / folder / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            result.save(destination)
        rotation = quaternion_to_rotation(row["camera"]["q"])
        translation = np.asarray(row["camera"]["t"], dtype=np.float64)
        world_to_camera = np.eye(4, dtype=np.float64)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = translation
        intrinsic = cropped_intrinsics(
            row["camera"]["focal_length"], width, height,
            left, top, side, size,
        )
        prepared.append({
            "frame_id": frame_id,
            "source_split": row["split"],
            "source_jpg_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "crop_left_top_side": [left, top, side],
            "foreground_fraction": round(float(np.asarray(alpha).mean() / 255), 6),
            "world_to_camera_opencv": world_to_camera.tolist(),
            "intrinsic_px": intrinsic.tolist(),
        })
    report = {
        "dataset": benchmark["dataset"],
        "object_id": benchmark["object_id"],
        "scene": benchmark["scene"],
        "input_ids": benchmark["input_ids"],
        "heldout_ids": benchmark["heldout_ids"],
        "output_size": size,
        "poses_are_object_to_camera": True,
        "frames": prepared,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
