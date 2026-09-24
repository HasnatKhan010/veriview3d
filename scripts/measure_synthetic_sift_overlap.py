"""Post hoc masked-SIFT robustness check of the frozen four/five-view sets."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from measure_synthetic_input_overlap import component_count  # noqa: E402

SPEC = ROOT / "benchmarks" / "synthetic_camera_transfer_v1.json"
DATA = ROOT / "data" / "nerf_synthetic_policy"
OUTPUT = ROOT / "results" / "synthetic_camera_transfer"


def features(path: Path) -> tuple:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (800, 800, 4):
        raise ValueError(f"Expected 800-pixel RGBA input: {path}")
    mask = cv2.erode((image[:, :, 3] > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create(nfeatures=3000).detectAndCompute(gray, mask)


def pair_report(a: tuple, b: tuple) -> dict:
    points_a, desc_a = a
    points_b, desc_b = b
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return {"ratio_matches": 0, "fundamental_inliers": 0}
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [best for best, second in pairs if best.distance < 0.75 * second.distance]
    inliers = 0
    if len(good) >= 8:
        xa = np.float32([points_a[match.queryIdx].pt for match in good])
        xb = np.float32([points_b[match.trainIdx].pt for match in good])
        _, valid = cv2.findFundamentalMat(xa, xb, cv2.FM_RANSAC, 2.0, 0.99)
        inliers = int(valid.sum()) if valid is not None else 0
    return {"ratio_matches": len(good), "fundamental_inliers": inliers}


def main() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    report = {"post_hoc": True, "heldout_images_used": False,
              "method": "masked SIFT nfeatures=3000, L2 0.75 ratio, F-RANSAC 2 px, exploratory graph edge >=8 inliers",
              "scenes": {}}
    for scene, four in spec["scenes"].items():
        fifth = spec["fifth_view_ids_from_existing_fixed_5_selection"][scene]
        ids = four + [fifth]
        computed = [features(DATA / scene / "train" / f"r_{frame_id}.png") for frame_id in ids]
        pairs = [{"a": ids[i], "b": ids[j], **pair_report(computed[i], computed[j])}
                 for i in range(5) for j in range(i + 1, 5)]
        report["scenes"][scene] = {
            "input_ids": ids,
            "keypoints": [len(row[0]) for row in computed],
            "pairs": pairs,
            "four_view_components": component_count(four, [row for row in pairs if row["b"] != fifth]),
            "five_view_components": component_count(ids, pairs),
        }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "sift_overlap.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({scene: {"keypoints": row["keypoints"],
                              "four_components": row["four_view_components"],
                              "five_components": row["five_view_components"],
                              "pair_inliers": [case["fundamental_inliers"] for case in row["pairs"]]}
                      for scene, row in report["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
