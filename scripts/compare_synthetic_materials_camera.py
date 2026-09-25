"""Summarize the frozen Materials camera/background and focal diagnostics."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_materials_camera_v1.json"
BASE = ROOT / "results" / "synthetic_materials_camera"
CAMERA = BASE / "gpu_v1" / "synthetic_camera_transfer_report.json"
OUTPUT = BASE / "comparison.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    spec, camera = read(SPEC), read(CAMERA)
    if camera["overall_status"] != "ok" or camera["heldout_images_used"]:
        raise ValueError("Materials camera run failed or mounted reserved images")
    if camera["source_commit"] != spec["source_commit"] or camera["variants"] != spec["variants"]:
        raise ValueError("Materials model variants or source revision differ")
    if list(camera["scenes"]) != ["materials"] or any(
        camera["scenes"]["materials"][variant]["input_ids"] != spec["scenes"]["materials"]
        for variant in spec["variants"]
    ):
        raise ValueError("Materials input scene or order differs")
    paths = {
        "raw_rgb": BASE / "hull_raw" / "report.json",
        "alpha_white": BASE / "hull_white" / "report.json",
        "raw_oracle_focal": BASE / "hull_raw_gt_focal" / "report.json",
        "white_oracle_focal_0p9": BASE / "hull_white_gt_focal_0p9" / "report.json",
        "white_oracle_focal_1p0": BASE / "hull_white_gt_focal" / "report.json",
        "white_oracle_focal_1p1": BASE / "hull_white_gt_focal_1p1" / "report.json",
    }
    reports = {key: read(path) for key, path in paths.items()}
    expected = {
        "raw_rgb": ("raw_rgb", None),
        "alpha_white": ("alpha_white", None),
        "raw_oracle_focal": ("raw_rgb", 1.0),
        "white_oracle_focal_0p9": ("alpha_white", 0.9),
        "white_oracle_focal_1p0": ("alpha_white", 1.0),
        "white_oracle_focal_1p1": ("alpha_white", 1.1),
    }
    for key, report in reports.items():
        variant, focal_scale = expected[key]
        if (report["source_commit"] != spec["source_commit"] or
                report["camera_variant"] != variant or
                report["oracle_focal_scale"] != focal_scale or
                report["post_hoc_oracle_focal_diagnostic"] != (focal_scale is not None) or
                report["heldout_images_used_for_fitting"] or
                list(report["scenes"]) != ["materials"]):
            raise ValueError(f"Materials hull provenance differs for {key}")
    rows = {key: report["scenes"]["materials"] for key, report in reports.items()}
    if any(row["input_ids"] != spec["scenes"]["materials"] for row in rows.values()):
        raise ValueError("Materials hull input IDs differ")
    heldout_keys = [str(frame_id) for frame_id in spec["heldout_ids"]]
    if any(list(row["estimated"]["heldout_iou"]) != heldout_keys for row in rows.values()):
        raise ValueError("Materials reserved view order differs")
    known = {row["annotated"]["mean_iou"] for row in rows.values()}
    if len(known) != 1:
        raise ValueError("Materials annotated-camera control changed")
    raw, white = rows["raw_rgb"], rows["alpha_white"]
    per_view = {
        key: round(white["estimated"]["heldout_iou"][key] - raw["estimated"]["heldout_iou"][key], 5)
        for key in heldout_keys
    }
    result = {
        "source_commit": spec["source_commit"], "input_ids": spec["scenes"]["materials"],
        "heldout_ids": spec["heldout_ids"], "known_camera_mean_iou": next(iter(known)),
        "estimated_camera_mean_iou": {key: row["estimated"]["mean_iou"] for key, row in rows.items()},
        "white_minus_raw_mean_iou": round(white["estimated"]["mean_iou"] - raw["estimated"]["mean_iou"], 5),
        "white_minus_raw_per_view": per_view,
        "white_minus_raw_views_improved": sum(value > 0 for value in per_view.values()),
        "camera_input_center_rms": {key: camera["scenes"]["materials"][key]["normalized_input_center_rms"]
                                    for key in spec["variants"]},
        "predicted_mean_fx_518px": {key: row["mean_predicted_fx_518px"] for key, row in
                                    (("raw_rgb", raw), ("alpha_white", white))},
        "annotated_fx_518px": raw["annotated_fx_518px"],
        "oracle_focal_scope": "annotated synthetic focal, post hoc diagnostic; not measured phone calibration",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
