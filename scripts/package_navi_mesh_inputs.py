"""Package only four masked NAVI source views for a private mesh-model pilot."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "hasnatkhan010/veriview3d-navi-rhino-mesh-inputs-v1"
ROLE_IDS = {"front": 22, "left": 14, "back": 6, "right": 13}


def main() -> None:
    source = ROOT / "data" / "navi_rhino" / "processed_v1"
    output = ROOT / "data" / "navi_rhino" / "mesh_inputs_upload"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if set(ROLE_IDS.values()) != set(manifest["input_ids"]):
        raise ValueError("Mesh-input IDs differ from frozen NAVI inputs")
    output.mkdir(parents=True, exist_ok=True)
    for role, frame_id in ROLE_IDS.items():
        shutil.copyfile(source / "rgba" / f"{frame_id:03}.png", output / f"{role}.png")
    (output / "mesh_input_manifest.json").write_text(json.dumps({
        "dataset": manifest["dataset"],
        "scene": manifest["scene"],
        "source_input_ids": manifest["input_ids"],
        "reserved_heldout_ids": manifest["heldout_ids"],
        "role_to_frame_id": ROLE_IDS,
        "role_assignment": "approximate cardinal ordering from annotated camera-center azimuth; elevations differ and are not canonical",
        "source": "four RGBA crops from frozen NAVI pilot; held-out RGB/masks excluded",
    }, indent=2) + "\n", encoding="utf-8")
    (output / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Rhino Mesh Inputs",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only four masked input views of the NAVI v1.0 rhino scene. No held-out photos. Dataset redistribution rights not asserted.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(ROLE_IDS)} input-only photos at {output}")


if __name__ == "__main__":
    main()
