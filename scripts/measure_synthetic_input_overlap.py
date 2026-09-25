"""Measure masked feature overlap on the three frozen four-view scene inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_overlap import pair_report  # noqa: E402

SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
DATA = ROOT / "data" / "nerf_synthetic_policy"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer"


def component_count(ids: list[int], pairs: list[dict], minimum_inliers: int = 8) -> int:
    adjacency = {frame_id: set() for frame_id in ids}
    for row in pairs:
        if row["fundamental_inliers"] >= minimum_inliers:
            adjacency[row["a"]].add(row["b"])
            adjacency[row["b"]].add(row["a"])
    remaining = set(ids)
    count = 0
    while remaining:
        count += 1
        pending = [remaining.pop()]
        while pending:
            frame_id = pending.pop()
            newly_seen = adjacency[frame_id] & remaining
            remaining -= newly_seen
            pending.extend(newly_seen)
    return count


def features(path: Path) -> tuple:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (800, 800, 4):
        raise ValueError(f"Expected 800-pixel RGBA input: {path}")
    mask = cv2.erode((image[:, :, 3] > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.ORB_create(nfeatures=3000).detectAndCompute(gray, mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    report = {"input_ids": spec["scenes"], "heldout_images_used": False, "scenes": {},
              "method": "masked ORB, 0.75 ratio test, fundamental-matrix RANSAC 2 px, no acceptance threshold"}
    for scene, ids in spec["scenes"].items():
        computed = [features(DATA / scene / "train" / f"r_{frame_id}.png") for frame_id in ids]
        pairs = []
        for i in range(4):
            for j in range(i + 1, 4):
                pairs.append({"a": ids[i], "b": ids[j], **pair_report(computed[i], computed[j])})
        report["scenes"][scene] = {
            "keypoints_per_input": [len(row[0]) for row in computed],
            "pairwise": pairs,
            "mean_fundamental_inliers": round(float(np.mean([row["fundamental_inliers"] for row in pairs])), 2),
            "four_view_components_at_eight_inliers": component_count(ids, pairs),
        }
        if "fifth_view_ids_from_existing_fixed_5_selection" in spec:
            fifth_id = spec["fifth_view_ids_from_existing_fixed_5_selection"][scene]
            if fifth_id in ids or fifth_id in spec["heldout_ids"]:
                raise ValueError(f"Invalid frozen fifth view for {scene}")
            fifth = features(DATA / scene / "train" / f"r_{fifth_id}.png")
            fifth_pairs = [{"a": frame_id, "b": fifth_id, **pair_report(row, fifth)}
                           for frame_id, row in zip(ids, computed)]
            report["scenes"][scene].update({
                "fifth_view_id": fifth_id,
                "fifth_view_keypoints": len(fifth[0]),
                "fifth_view_pairs": fifth_pairs,
                "fifth_connects_at_eight_inliers": any(row["fundamental_inliers"] >= 8 for row in fifth_pairs),
                "five_view_components_at_eight_inliers": component_count(ids + [fifth_id], pairs + fifth_pairs),
            })
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "input_overlap.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({scene: {"keypoints": row["keypoints_per_input"],
                              "pair_inliers": [pair["fundamental_inliers"] for pair in row["pairwise"]],
                              "mean_pair_inliers": row["mean_fundamental_inliers"],
                              "fifth_id": row.get("fifth_view_id"),
                              "fifth_pair_inliers": [pair["fundamental_inliers"] for pair in row.get("fifth_view_pairs", [])],
                              "fifth_connects_at_eight_inliers": row.get("fifth_connects_at_eight_inliers"),
                              "components_4": row["four_view_components_at_eight_inliers"],
                              "components_5": row.get("five_view_components_at_eight_inliers")}
                      for scene, row in report["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
