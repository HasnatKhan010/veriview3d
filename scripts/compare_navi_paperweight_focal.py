"""Summarize frozen paperweight baseline and oracle-focal hull reports."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "navi_paperweight_focal_v1.json"
BASE = ROOT / "results" / "navi_second"
OUTPUT = BASE / "focal_comparison.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    spec = read(SPEC)
    paths = {
        "predicted": BASE / "hull_v1" / "report.json",
        "oracle_0p9": BASE / "hull_oracle_focal_0p9" / "report.json",
        "oracle_1p0": BASE / "hull_oracle_focal_1p0" / "report.json",
        "oracle_1p1": BASE / "hull_oracle_focal_1p1" / "report.json",
    }
    reports = {name: read(path) for name, path in paths.items()}
    expected_scale = {"predicted": None, "oracle_0p9": 0.9,
                      "oracle_1p0": 1.0, "oracle_1p1": 1.1}
    for name, report in reports.items():
        if (report["object_id"] != spec["object_id"] or report["scene"] != spec["scene"] or
                report["input_ids"] != spec["input_ids"] or report["heldout_ids"] != spec["heldout_ids"] or
                report["grid_resolution"] != 128 or report["grid_bounds_each_axis"] != [-1.5, 1.5] or
                report.get("oracle_focal_scale") != expected_scale[name] or
                report["heldout_images_used_for_fitting"] or not report["input_oracle_masks"] or
                not report["input_oracle_center_alignment"]):
            raise ValueError(f"Focal comparison provenance differs in {name}")
    known = {report["annotated"]["mean_silhouette_iou"] for report in reports.values()}
    if len(known) != 1:
        raise ValueError("Known-camera hull control changed")
    ids = spec["heldout_ids"]
    if any([row["frame_id"] for row in report["estimated"]["per_view"]] != ids for report in reports.values()):
        raise ValueError("Reserved view order changed")
    baseline = reports["predicted"]["estimated"]
    estimated = {name: report["estimated"]["mean_silhouette_iou"] for name, report in reports.items()}
    per_view = {}
    improved = {}
    for name in ("oracle_0p9", "oracle_1p0", "oracle_1p1"):
        deltas = {str(frame_id): round(variant["silhouette_iou"] - original["silhouette_iou"], 5)
                  for frame_id, original, variant in zip(ids, baseline["per_view"], reports[name]["estimated"]["per_view"])}
        per_view[name] = deltas
        improved[name] = sum(delta > 0 for delta in deltas.values())
    result = {
        "object_id": spec["object_id"], "scene": spec["scene"],
        "input_ids": spec["input_ids"], "heldout_ids": ids,
        "known_camera_mean_iou": next(iter(known)),
        "estimated_mean_iou": estimated,
        "exact_oracle_minus_predicted_mean_iou": round(estimated["oracle_1p0"] - estimated["predicted"], 5),
        "oracle_minus_predicted_per_view": per_view,
        "oracle_views_improved": improved,
        "predicted_mean_fx_px_518": reports["oracle_1p0"]["predicted_mean_fx_px_518"],
        "annotated_mean_fx_px_518": reports["oracle_1p0"]["annotated_mean_fx_px_518"],
        "caveat": spec["oracle_scope"],
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
