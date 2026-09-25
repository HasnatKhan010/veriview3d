"""Score the frozen third NAVI object once, using official masks only locally."""

import hashlib
import json
from pathlib import Path

from evaluate_capture_foreground import evaluate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    split = json.loads((ROOT / "benchmarks" / "navi_third_split_v1.json").read_text(encoding="utf-8"))
    boxes = json.loads((ROOT / "benchmarks" / "navi_third_boxes_v1.json").read_text(encoding="utf-8"))
    package_record = json.loads((ROOT / "benchmarks" / "navi_third_package_v1.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "benchmarks" / "navi_third_foreground_protocol_v1.json").read_text(encoding="utf-8"))
    source = ROOT / "data" / "navi_third" / split["object_id"] / split["scene"]
    package = ROOT / "results" / "navi_third" / "capture_foreground_input.zip"
    outputs = ROOT / "results" / "navi_third" / "foreground_gpu_v1"
    if (boxes["input_ids"] != split["input_ids"] or
            hashlib.sha256((source / "annotations.json").read_bytes()).hexdigest() != split["annotation_sha256"] or
            hashlib.sha256(package.read_bytes()).hexdigest() != package_record["zip_sha256"]):
        raise ValueError("Frozen third-object source or GPU package differs")
    references = []
    for frame_id in split["input_ids"]:
        key = f"{frame_id:03}"
        if hashlib.sha256((source / "images" / f"{key}.jpg").read_bytes()).hexdigest() != boxes["source_jpg_sha256"][key]:
            raise ValueError(f"Frozen RGB source {key} differs")
        references.append(source / "masks" / f"{key}.png")
    report = evaluate(package, outputs, references, ROOT / "data" / "navi_third_foreground_upload" / "capture.zip")
    report["protocol"] = "benchmarks/navi_third_foreground_protocol_v1.json"
    report["object_id"] = split["object_id"]
    report["scene"] = split["scene"]
    report["input_ids"] = split["input_ids"]
    gate = protocol["provisional_gate"]
    report["gate_passed"] = (report["mean_iou"] >= gate["mean_iou_at_least"] and
                             report["minimum_iou"] >= gate["every_image_iou_at_least"])
    report["scope"] = protocol["scope"]
    output = ROOT / "results" / "navi_third" / "foreground_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
