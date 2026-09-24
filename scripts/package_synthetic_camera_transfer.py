"""Package exactly 12 frozen synthetic inputs for a private Kaggle camera test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
SOURCE = ROOT / "data" / "nerf_synthetic_policy"
OUTPUT = ROOT / "data" / "synthetic_camera_transfer_upload"
DATASET_ID = "hasnatkhan010/veriview3d-synthetic-camera-transfer-v1"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for scene, frame_ids in spec["scenes"].items():
        if len(frame_ids) != 4 or len(set(frame_ids)) != 4 or set(frame_ids) & set(spec["heldout_ids"]):
            raise ValueError(f"Invalid frozen split for {scene}")
        metadata = json.loads((SOURCE / scene / "transforms_train.json").read_text(encoding="utf-8"))
        by_id = {int(Path(row["file_path"]).name.removeprefix("r_")): row for row in metadata["frames"]}
        rows[scene] = []
        for frame_id in frame_ids:
            source = SOURCE / scene / "train" / f"r_{frame_id}.png"
            with Image.open(source) as image:
                if image.size != (800, 800) or image.mode != "RGBA":
                    raise ValueError(f"Unexpected synthetic image {source}")
            destination = OUTPUT / f"{scene}_{frame_id:03}.png"
            shutil.copyfile(source, destination)
            rows[scene].append({
                "frame_id": frame_id,
                "file": destination.name,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "camera_to_world_opengl": by_id[frame_id]["transform_matrix"],
            })
    manifest = {"spec": spec, "frames": rows, "heldout_images_packaged": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Synthetic Three-Category Camera Inputs",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only four inputs each from drums, ficus and ship. No held-out images. Source: pinned NeRF Synthetic mirror listed in manifest.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scenes": list(rows), "input_images": sum(map(len, rows.values())),
                      "heldout_images_packaged": False, "destination": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
