"""Compare raw, alpha-black and alpha-white camera hulls on reserved views."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_background_camera_v1.json"
RAW = ROOT / "results" / "synthetic_camera_transfer" / "estimated_hull_v1" / "report.json"
BLACK = ROOT / "results" / "synthetic_background_camera" / "hull_black" / "report.json"
WHITE = ROOT / "results" / "synthetic_background_camera" / "hull_white" / "report.json"
RAW_CAMERA = ROOT / "results" / "synthetic_camera_transfer" / "gpu_v1" / "synthetic_camera_transfer_report.json"
VARIANT_CAMERA = ROOT / "results" / "synthetic_background_camera" / "gpu_v1" / "synthetic_camera_transfer_report.json"
OUTPUT = ROOT / "results" / "synthetic_background_camera" / "comparison.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    spec, raw, black, white, raw_camera, camera = map(read, (SPEC, RAW, BLACK, WHITE, RAW_CAMERA, VARIANT_CAMERA))
    if camera["overall_status"] != "ok" or camera["heldout_images_used"]:
        raise ValueError("Background camera run failed or used reserved images")
    if camera["variants"] != spec["variants"] or camera["source_commit"] != spec["source_commit"]:
        raise ValueError("Camera variants or source revision differ")
    if list(spec["scenes"]) != list(raw["scenes"]) or list(spec["scenes"]) != list(camera["scenes"]):
        raise ValueError("Scene order differs")
    if black["camera_variant"] != "alpha_black" or white["camera_variant"] != "alpha_white":
        raise ValueError("Hull reports have wrong preprocessing labels")
    report = {"source_commit": spec["source_commit"], "heldout_ids": spec["heldout_ids"], "scenes": {}}
    for scene, ids in spec["scenes"].items():
        variants = {"raw": raw["scenes"][scene], "alpha_black": black["scenes"][scene],
                    "alpha_white": white["scenes"][scene]}
        if any(row["input_ids"] != ids for row in variants.values()):
            raise ValueError(f"Input IDs differ for {scene}")
        heldout_keys = [str(frame_id) for frame_id in spec["heldout_ids"]]
        if any(list(row["estimated"]["heldout_iou"]) != heldout_keys for row in variants.values()):
            raise ValueError(f"Reserved view order differs for {scene}")
        known = [row["annotated"]["mean_iou"] for row in variants.values()]
        if len(set(known)) != 1:
            raise ValueError(f"Annotated-camera control changed for {scene}")
        scores = {name: row["estimated"]["mean_iou"] for name, row in variants.items()}
        differences = {
            "black_minus_raw": round(scores["alpha_black"] - scores["raw"], 5),
            "white_minus_raw": round(scores["alpha_white"] - scores["raw"], 5),
            "white_minus_black": round(scores["alpha_white"] - scores["alpha_black"], 5),
        }
        paired = {
            name: {key: round(variants[left]["estimated"]["heldout_iou"][key] -
                              variants[right]["estimated"]["heldout_iou"][key], 5)
                   for key in heldout_keys}
            for name, left, right in (("black_minus_raw", "alpha_black", "raw"),
                                      ("white_minus_raw", "alpha_white", "raw"),
                                      ("white_minus_black", "alpha_white", "alpha_black"))
        }
        report["scenes"][scene] = {
            "input_ids": ids, "known_camera_mean_iou": known[0],
            "estimated_camera_mean_iou": scores, "mean_differences": differences,
            "per_view_differences": paired,
            "views_improved": {name: sum(value > 0 for value in rows.values()) for name, rows in paired.items()},
            "input_center_rms": {"raw": raw_camera["scenes"][scene]["normalized_input_center_rms"],
                                 **{variant: camera["scenes"][scene][variant]["normalized_input_center_rms"]
                                    for variant in spec["variants"]}},
        }
    report["scene_balanced_mean_differences"] = {
        key: round(float(np.mean([row["mean_differences"][key] for row in report["scenes"].values()])), 5)
        for key in ("black_minus_raw", "white_minus_raw", "white_minus_black")
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
