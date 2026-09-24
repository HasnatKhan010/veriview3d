"""Package private camera metadata only for the frozen appearance GPU trial."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_appearance_transfer_v1.json"
CAMERAS = ROOT / "results" / "synthetic_camera_transfer" / "gpu_v1" / "synthetic_camera_transfer_report.json"
INPUT_MANIFEST = ROOT / "data" / "synthetic_camera_transfer_upload" / "manifest.json"
OUTPUT = ROOT / "data" / "synthetic_appearance_metadata_upload"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    report = json.loads(CAMERAS.read_text(encoding="utf-8"))
    input_manifest = json.loads(INPUT_MANIFEST.read_text(encoding="utf-8"))
    if report["source_commit"] != spec["source_commit"] or report["overall_status"] != "ok" or report["heldout_images_used"]:
        raise ValueError("Camera report disagrees with frozen protocol")
    if input_manifest["spec"]["source_commit"] != spec["source_commit"] or input_manifest["heldout_images_packaged"]:
        raise ValueError("Input package disagrees with frozen protocol")
    package = {"spec": spec, "heldout_images_packaged": False, "scenes": {}}
    for scene, ids in spec["scenes"].items():
        camera_row = report["scenes"][scene]
        if camera_row["status"] != "ok" or camera_row["input_ids"] != ids:
            raise ValueError(f"Camera report input mismatch for {scene}")
        if [row["frame_id"] for row in input_manifest["frames"][scene]] != ids:
            raise ValueError(f"Input package mismatch for {scene}")
        metadata = json.loads((ROOT / "data" / "nerf_synthetic_policy" / scene / "transforms_train.json").read_text(encoding="utf-8"))
        by_id = {int(Path(frame["file_path"]).name.split("_")[-1]): frame["transform_matrix"]
                 for frame in metadata["frames"]}
        if not set(ids + spec["heldout_ids"]).issubset(by_id):
            raise ValueError(f"Missing frozen camera poses for {scene}")
        for row in input_manifest["frames"][scene]:
            if row["camera_to_world_opengl"] != by_id[row["frame_id"]]:
                raise ValueError(f"Annotated input pose differs in {scene}")
        package["scenes"][scene] = {
            "camera_angle_x": metadata["camera_angle_x"],
            "annotated_input_c2w_opengl": [by_id[frame_id] for frame_id in ids],
            "annotated_heldout_c2w_opengl": [by_id[frame_id] for frame_id in spec["heldout_ids"]],
            "vggt_input_world_to_camera_opencv": camera_row["predicted_world_to_camera_opencv"],
            "vggt_input_intrinsics_518px": camera_row["predicted_intrinsics_px"],
        }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "appearance_camera_manifest.json").write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "title": "VeriView3D Synthetic Appearance Cameras",
        "id": spec["derived_camera_dataset"],
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only derived cameras and frozen input/evaluation camera metadata. No source or held-out images.",
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Packaged camera metadata for {list(package['scenes'])}; no images: {OUTPUT}")


if __name__ == "__main__":
    main()
