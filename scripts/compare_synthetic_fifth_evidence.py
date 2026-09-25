"""Cross-check frozen inputs across overlap and oracle-hull pilot reports.

Run after the view-policy and three-category local diagnostics. The overlap
numbers describe input-only feature matching; hull IoU uses annotated poses
and masks on reserved views. This script does not estimate a camera or 3D model.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
POLICY = ROOT / "results" / "view_guidance_policy" / "report.json"
ORB = ROOT / "results" / "synthetic_camera_transfer" / "input_overlap.json"
SIFT = ROOT / "results" / "synthetic_camera_transfer" / "sift_overlap.json"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer" / "combined_evidence.json"


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing prerequisite report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require_equal(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def main() -> None:
    spec, policy, orb, sift = (read_json(path) for path in (SPEC, POLICY, ORB, SIFT))
    require_equal(policy["dataset_commit"], spec["source_commit"], "source revision")
    require_equal(policy["heldout_ids"], spec["heldout_ids"], "heldout IDs")
    require_equal(orb["input_ids"], spec["scenes"], "ORB input IDs")
    require_equal(orb["heldout_images_used"], False, "ORB heldout usage")
    require_equal(sift["heldout_images_used"], False, "SIFT heldout usage")
    require_equal(set(policy["evaluation_scenes"]), set(spec["scenes"]), "evaluation scenes")
    require_equal(set(orb["scenes"]), set(spec["scenes"]), "ORB scenes")
    require_equal(set(sift["scenes"]), set(spec["scenes"]), "SIFT scenes")

    rows = {}
    for scene, ids in spec["scenes"].items():
        fifth = spec["fifth_view_ids_from_existing_fixed_5_selection"][scene]
        four = policy["scenes"][scene]["fixed_4"]
        five = policy["scenes"][scene]["fixed_5"]
        orb_row = orb["scenes"][scene]
        sift_row = sift["scenes"][scene]
        require_equal(four["selected_ids"], ids, f"{scene} policy four IDs")
        require_equal(five["selected_ids"], ids + [fifth], f"{scene} policy five IDs")
        require_equal(orb_row["fifth_view_id"], fifth, f"{scene} ORB fifth ID")
        require_equal(sift_row["input_ids"], ids + [fifth], f"{scene} SIFT IDs")
        for label, policy_row in (("four", four), ("five", five)):
            require_equal(policy_row["status"], "ok", f"{scene} {label} policy status")
            require_equal(set(map(int, policy_row["heldout_iou"])), set(spec["heldout_ids"]),
                          f"{scene} {label} heldout scores")
        rows[scene] = {
            "input_ids": ids,
            "fifth_id": fifth,
            "orb_components_four": orb_row["four_view_components_at_eight_inliers"],
            "orb_components_five": orb_row["five_view_components_at_eight_inliers"],
            "sift_components_four": sift_row["four_view_components"],
            "sift_components_five": sift_row["five_view_components"],
            "oracle_hull_heldout_mean_iou_four": four["mean_iou"],
            "oracle_hull_heldout_mean_iou_five": five["mean_iou"],
            "oracle_hull_heldout_mean_iou_gain": round(five["mean_iou"] - four["mean_iou"], 5),
        }

    result = {
        "caveat": "Post hoc comparison of different diagnostics: feature graphs use input images; visual hull uses annotated poses/masks and eight heldout silhouettes. No camera-transfer or phone-photo score.",
        "source_commit": spec["source_commit"],
        "heldout_ids": spec["heldout_ids"],
        "scenes": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("scene  ORB 4->5  SIFT 4->5  oracle hull IoU 4->5 (gain)")
    for scene, row in rows.items():
        print(f"{scene:<6} {row['orb_components_four']}->{row['orb_components_five']:<4} "
              f"{row['sift_components_four']}->{row['sift_components_five']:<5} "
              f"{row['oracle_hull_heldout_mean_iou_four']:.5f}->"
              f"{row['oracle_hull_heldout_mean_iou_five']:.5f} "
              f"(+{row['oracle_hull_heldout_mean_iou_gain']:.5f})")


if __name__ == "__main__":
    main()
