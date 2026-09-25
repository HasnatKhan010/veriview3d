"""Package frozen four- or five-input synthetic scenes for a private Kaggle camera test."""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for scene, frame_ids in spec["scenes"].items():
        if len(frame_ids) not in (4, 5) or len(set(frame_ids)) != len(frame_ids) or set(frame_ids) & set(spec["heldout_ids"]):
            raise ValueError(f"Invalid frozen split for {scene}")
        metadata = json.loads((SOURCE / scene / "transforms_train.json").read_text(encoding="utf-8"))
        by_id = {int(Path(row["file_path"]).name.removeprefix("r_")): row for row in metadata["frames"]}
        rows[scene] = []
        for frame_id in frame_ids:
            source = SOURCE / scene / "train" / f"r_{frame_id}.png"
            with Image.open(source) as image:
                if image.size != (800, 800) or image.mode != "RGBA":
                    raise ValueError(f"Unexpected synthetic image {source}")
            destination = output / f"{scene}_{frame_id:03}.png"
            shutil.copyfile(source, destination)
            rows[scene].append({
                "frame_id": frame_id,
                "file": destination.name,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "camera_to_world_opengl": by_id[frame_id]["transform_matrix"],
            })
    manifest = {"spec": spec, "frames": rows, "heldout_images_packaged": False}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    view_count = len(next(iter(spec["scenes"].values())))
    if any(len(ids) != view_count for ids in spec["scenes"].values()):
        raise ValueError("Every scene must have the same number of input views")
    (output / "dataset-metadata.json").write_text(json.dumps({
        "title": f"VeriView3D Synthetic {view_count}-View Camera Inputs",
        "id": spec.get("camera_dataset", DATASET_ID),
        "licenses": [{"name": "unknown"}],
        "description": f"Private research-only {view_count} inputs each from {', '.join(rows)}. No held-out images. Source: pinned NeRF Synthetic mirror listed in manifest.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scenes": list(rows), "input_images": sum(map(len, rows.values())),
                      "heldout_images_packaged": False, "destination": str(output)}, indent=2))


if __name__ == "__main__":
    main()
