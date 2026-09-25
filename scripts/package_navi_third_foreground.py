"""Package frozen third NAVI RGB inputs and boxes without reading reference data."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.capture_package import build_foreground_package  # noqa: E402
from veriview3d.session_store import CaptureSessionStore  # noqa: E402

SPEC = ROOT / "benchmarks" / "navi_third_boxes_v1.json"
SPLIT = ROOT / "benchmarks" / "navi_third_split_v1.json"
OUTPUT = ROOT / "results" / "navi_third" / "capture_foreground_input.zip"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    if (spec["object_id"] != split["object_id"] or spec["scene"] != split["scene"] or
            spec["input_ids"] != split["input_ids"] or len(spec["input_ids"]) != 4):
        raise ValueError("Frozen third-object boxes and view split differ")
    source = ROOT / "data" / "navi_third" / spec["object_id"] / spec["scene"] / "images"
    store = CaptureSessionStore(ROOT / "data" / "sessions")
    session_id = store.create()
    try:
        for index, frame_id in enumerate(spec["input_ids"], 1):
            key = f"{frame_id:03}"
            photo_bytes = (source / f"{key}.jpg").read_bytes()
            if hashlib.sha256(photo_bytes).hexdigest() != spec["source_jpg_sha256"][key]:
                raise ValueError(f"Source RGB photo {key} checksum differs")
            saved = store.add_photo(session_id, photo_bytes)
            store.set_box(session_id, index, spec["boxes"][key],
                          hashlib.sha256(saved.read_bytes()).hexdigest())
        manifest = build_foreground_package(store, session_id, OUTPUT)
    finally:
        store.delete(session_id)
    print(json.dumps({"output": str(OUTPUT), "photos": len(manifest["photos"]),
                      "zip_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                      "bytes": OUTPUT.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
