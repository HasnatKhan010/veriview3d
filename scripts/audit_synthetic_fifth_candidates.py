"""Retrospective, input-image-dependent upper bound over cached fifth views."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_overlap import pair_report  # noqa: E402
from measure_synthetic_input_overlap import component_count, features  # noqa: E402

SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
DATA = ROOT / "data" / "nerf_synthetic_policy"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer"


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    baseline = json.loads((OUTPUT / "input_overlap.json").read_text(encoding="utf-8"))
    report = {"post_hoc": True, "heldout_images_used": False, "candidate_source": "locally cached earlier policy-study images only",
              "ranking": "fewest eight-inlier components, then most total pair inliers, then lowest ID", "scenes": {}}
    for scene, input_ids in spec["scenes"].items():
        existing = baseline["scenes"][scene]["pairwise"]
        input_features = [features(DATA / scene / "train" / f"r_{frame_id}.png") for frame_id in input_ids]
        excluded = set(input_ids) | set(spec["heldout_ids"])
        candidate_ids = sorted(int(path.stem.removeprefix("r_"))
                               for path in (DATA / scene / "train").glob("r_*.png")
                               if int(path.stem.removeprefix("r_")) not in excluded)
        candidates = []
        for candidate_id in candidate_ids:
            candidate_features = features(DATA / scene / "train" / f"r_{candidate_id}.png")
            pairs = [{"a": frame_id, "b": candidate_id, **pair_report(row, candidate_features)}
                     for frame_id, row in zip(input_ids, input_features)]
            candidates.append({
                "frame_id": candidate_id,
                "pair_inliers": [row["fundamental_inliers"] for row in pairs],
                "components_with_candidate": component_count(input_ids + [candidate_id], existing + pairs),
                "total_pair_inliers": sum(row["fundamental_inliers"] for row in pairs),
            })
        best = min(candidates, key=lambda row: (row["components_with_candidate"],
                                               -row["total_pair_inliers"], row["frame_id"])) if candidates else None
        fixed_id = spec["fifth_view_ids_from_existing_fixed_5_selection"][scene]
        report["scenes"][scene] = {
            "original_four_components": baseline["scenes"][scene]["four_view_components_at_eight_inliers"],
            "fixed_fifth_id": fixed_id,
            "fixed_fifth_components": baseline["scenes"][scene]["five_view_components_at_eight_inliers"],
            "cached_candidate_count": len(candidates),
            "best_cached_candidate": best,
            "candidates": candidates,
        }
    (OUTPUT / "fifth_candidate_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({scene: {k: row[k] for k in ("original_four_components", "fixed_fifth_id",
                                                  "fixed_fifth_components", "cached_candidate_count",
                                                  "best_cached_candidate")}
                      for scene, row in report["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
