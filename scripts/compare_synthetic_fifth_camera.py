"""Compare frozen four/five-input camera hulls on every paired reserved view."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FOUR_SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
FIVE_SPEC = ROOT / "benchmarks" / "synthetic_fifth_camera_v1.json"
FOUR_HULL = ROOT / "results" / "synthetic_camera_transfer" / "estimated_hull_v1" / "report.json"
FIVE_HULL = ROOT / "results" / "synthetic_fifth_camera" / "estimated_hull_v1" / "report.json"
FIVE_CAMERA = ROOT / "results" / "synthetic_fifth_camera" / "gpu_v1" / "synthetic_camera_transfer_report.json"
OUTPUT = ROOT / "results" / "synthetic_fifth_camera" / "comparison.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    four_spec, five_spec = read(FOUR_SPEC), read(FIVE_SPEC)
    four, five, camera = read(FOUR_HULL), read(FIVE_HULL), read(FIVE_CAMERA)
    if four_spec["heldout_ids"] != five_spec["heldout_ids"] or four_spec["source_commit"] != five_spec["source_commit"]:
        raise ValueError("Four/five source revision or reserved views differ")
    if list(four_spec["scenes"]) != list(five_spec["scenes"]) or list(five_spec["scenes"]) != list(camera["scenes"]):
        raise ValueError("Four/five scene order differs")
    if camera["overall_status"] != "ok" or camera["heldout_images_used"]:
        raise ValueError("Five-input camera run failed or mounted reserved images")
    report = {
        "source_commit": five_spec["source_commit"],
        "heldout_ids": five_spec["heldout_ids"],
        "gauge": "first four annotated input centers in both branches",
        "scenes": {},
    }
    for scene, ids in five_spec["scenes"].items():
        if four_spec["scenes"][scene] != ids[:4] or camera["scenes"][scene]["input_ids"] != ids:
            raise ValueError(f"Five-input scene is not a one-photo extension for {scene}")
        old, new = four["scenes"][scene], five["scenes"][scene]
        if old["input_ids"] != ids[:4] or new["input_ids"] != ids:
            raise ValueError(f"Hull input IDs differ for {scene}")
        ids_as_strings = [str(frame_id) for frame_id in five_spec["heldout_ids"]]
        for branch in ("annotated", "estimated"):
            if list(old[branch]["heldout_iou"]) != ids_as_strings or list(new[branch]["heldout_iou"]) != ids_as_strings:
                raise ValueError(f"Reserved-view order differs for {scene} {branch}")
        per_view = {
            key: round(new["estimated"]["heldout_iou"][key] - old["estimated"]["heldout_iou"][key], 5)
            for key in ids_as_strings
        }
        known_per_view = {
            key: round(new["annotated"]["heldout_iou"][key] - old["annotated"]["heldout_iou"][key], 5)
            for key in ids_as_strings
        }
        known_gain = round(new["annotated"]["mean_iou"] - old["annotated"]["mean_iou"], 5)
        estimated_gain = round(new["estimated"]["mean_iou"] - old["estimated"]["mean_iou"], 5)
        report["scenes"][scene] = {
            "four_input_ids": ids[:4], "fifth_input_id": ids[4],
            "known_camera_mean_iou_4": old["annotated"]["mean_iou"],
            "known_camera_mean_iou_5": new["annotated"]["mean_iou"],
            "known_camera_gain": known_gain,
            "known_reserved_views_improved": sum(value > 0 for value in known_per_view.values()),
            "estimated_camera_mean_iou_4": old["estimated"]["mean_iou"],
            "estimated_camera_mean_iou_5": new["estimated"]["mean_iou"],
            "estimated_camera_gain": estimated_gain,
            "estimated_five_minus_four_per_view": per_view,
            "reserved_views_improved": sum(value > 0 for value in per_view.values()),
            "first_four_center_rms_in_five_input_run": camera["scenes"][scene]["normalized_input_center_rms"],
            "fifth_center_residual_normalized": camera["scenes"][scene]["fifth_center_residual_normalized_by_first_four_radius"],
            "fifth_forward_error_degrees": camera["scenes"][scene]["fifth_forward_error_degrees"],
        }
    report["scene_balanced_mean_known_camera_gain"] = round(float(np.mean([
        row["known_camera_gain"] for row in report["scenes"].values()
    ])), 5)
    report["scene_balanced_mean_estimated_camera_gain"] = round(float(np.mean([
        row["estimated_camera_gain"] for row in report["scenes"].values()
    ])), 5)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
