"""Package only four frozen second-object NAVI inputs for private Kaggle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "navi_second"
SOURCE = BASE / "processed_v1"
OUTPUT = BASE / "kaggle_input_v1"
SPEC = ROOT / "benchmarks" / "navi_second_v1.json"
DATASET_ID = "hasnatkhan010/veriview3d-navi-second-four-view-v1"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["object_id"] != spec["object_id"] or manifest["scene"] != spec["scene"] or
            manifest["input_ids"] != spec["input_ids"] or manifest["heldout_ids"] != spec["heldout_ids"] or
            manifest["annotation_sha256"] != spec["annotation_sha256"]):
        raise ValueError("Prepared scene differs from frozen benchmark")
    by_id = {row["frame_id"]: row for row in manifest["frames"]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame_id in spec["input_ids"]:
        filename = f"rgb_{frame_id:03}.png"
        source = SOURCE / "rgb" / f"{frame_id:03}.png"
        target = OUTPUT / filename
        shutil.copyfile(source, target)
        frames.append({"frame_id": frame_id, "file": filename,
                       "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                       "world_to_camera_opencv": by_id[frame_id]["world_to_camera_opencv"],
                       "intrinsic_px": by_id[frame_id]["intrinsic_px"]})
    packaged = {"source": spec["source"], "object_id": spec["object_id"],
                "scene": spec["scene"], "annotation_sha256": spec["annotation_sha256"],
                "input_ids": spec["input_ids"], "reserved_heldout_ids": spec["heldout_ids"],
                "heldout_images_packaged": False, "frames": frames}
    (OUTPUT / "manifest.json").write_text(json.dumps(packaged, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Second Object Four Views",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only four frozen RGB crops and input cameras from one official NAVI v1.0 multiview scene. No reserved photos or annotations for reconstruction. Original source: https://github.com/google/navi. Dataset redistribution rights are not asserted.",
    }, indent=2) + "\n", encoding="utf-8")
    expected = {"manifest.json", "dataset-metadata.json"} | {
        f"rgb_{frame_id:03}.png" for frame_id in spec["input_ids"]
    }
    actual = {path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError(f"Unexpected files in private input package: {sorted(actual ^ expected)}")
    print(json.dumps({"dataset_id": DATASET_ID, "input_ids": spec["input_ids"],
                      "heldout_images_packaged": False, "file_count": len(frames)}, indent=2))


if __name__ == "__main__":
    main()
