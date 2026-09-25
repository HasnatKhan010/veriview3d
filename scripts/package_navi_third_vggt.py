"""Package four frozen NAVI RGBs for the image-only private VGGT run."""

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "benchmarks" / "navi_third_split_v1.json"
BOXES = ROOT / "benchmarks" / "navi_third_boxes_v1.json"
PROTOCOL = ROOT / "benchmarks" / "navi_third_vggt_camera_v1.json"
OUTPUT = ROOT / "data" / "navi_third_vggt_upload"
DATASET_ID = "hasnatkhan010/veriview3d-navi-third-vggt-rgb-v1"
SIZE = 512


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    boxes = json.loads(BOXES.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    ids = protocol["four_input_ids"]
    if (ids != split["input_ids"] or ids != boxes["input_ids"] or
            protocol["eight_heldout_ids"] != split["heldout_ids"] or len(ids) != 4):
        raise ValueError("Frozen image-only input split differs")
    source = ROOT / "data" / "navi_third" / split["object_id"] / split["scene"] / "images"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame_id in ids:
        key = f"{frame_id:03}"
        source_photo = source / f"{key}.jpg"
        if sha(source_photo) != boxes["source_jpg_sha256"][key]:
            raise ValueError(f"Frozen source photo {key} differs")
        with Image.open(source_photo) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        scale = SIZE / max(width, height)
        resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (SIZE, SIZE), (127, 127, 127))
        canvas.paste(resized, ((SIZE - resized.width) // 2, (SIZE - resized.height) // 2))
        target = OUTPUT / f"rgb_{key}.png"
        canvas.save(target)
        frames.append({"frame_id": frame_id, "file": target.name, "sha256": sha(target),
                       "source_jpg_sha256": sha(source_photo), "source_width": width,
                       "source_height": height})
    manifest = {"source": split["source"], "object_id": split["object_id"],
                "scene": split["scene"], "annotation_sha256": split["annotation_sha256"],
                "input_ids": ids, "reserved_heldout_ids": split["heldout_ids"],
                "heldout_images_packaged": False,
                "preprocessing": "EXIF transpose, RGB, longest side 512, centered 512 square RGB(127,127,127)",
                "frames": frames}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Third Object VGGT RGB",
        "id": DATASET_ID, "licenses": [{"name": "unknown"}],
        "description": "Private research-only four NAVI RGBs, image-only VGGT camera diagnostic. Original source https://github.com/google/navi. No redistribution rights asserted.",
    }, indent=2) + "\n", encoding="utf-8")
    expected = {"manifest.json", "dataset-metadata.json"} | {row["file"] for row in frames}
    actual = {path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError(f"Unexpected private package files: {sorted(actual ^ expected)}")
    forbidden = {"camera", "intrinsic", "mask", "world_to_camera", "quaternion", "translation"}
    if any(word in json.dumps(manifest).lower() for word in forbidden):
        raise ValueError("Camera or mask information leaked into image-only manifest")
    print(json.dumps({"dataset_id": DATASET_ID, "manifest_sha256": sha(OUTPUT / "manifest.json"),
                      "input_ids": ids, "rgb_sha256": {str(row["frame_id"]): row["sha256"] for row in frames}}, indent=2))


if __name__ == "__main__":
    main()
