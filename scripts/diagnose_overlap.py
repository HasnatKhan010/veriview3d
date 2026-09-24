"""Measure tentative feature overlap between four or five real capture views.

This is a diagnostic, not a calibrated acceptance gate. A shared background
can create false matches; use --blue-background for THU-MVS Dog only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_features(path: Path, *, blue_background: bool) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    height, width = image.shape[:2]
    scale = min(1.0, 1024 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = None
    if blue_background:
        b, g, r = [image[:, :, channel].astype(np.float32) for channel in range(3)]
        blue = (b > 1.25 * r) & (b > 1.12 * g) & (b > 64)
        mask = (~blue).astype(np.uint8) * 255
        mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.ORB_create(nfeatures=3000).detectAndCompute(gray, mask)


def pair_report(first: tuple, second: tuple) -> dict:
    points_a, descriptors_a = first
    points_b, descriptors_b = second
    if descriptors_a is None or descriptors_b is None or len(descriptors_a) < 2 or len(descriptors_b) < 2:
        return {"keypoints_a": len(points_a), "keypoints_b": len(points_b), "ratio_matches": 0, "fundamental_inliers": 0}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [best for best, runner_up in matches if best.distance < 0.75 * runner_up.distance]
    inliers = 0
    if len(good) >= 8:
        a = np.float32([points_a[match.queryIdx].pt for match in good])
        b = np.float32([points_b[match.trainIdx].pt for match in good])
        _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.99)
        inliers = int(mask.sum()) if mask is not None else 0
    return {
        "keypoints_a": len(points_a),
        "keypoints_b": len(points_b),
        "ratio_matches": len(good),
        "fundamental_inliers": inliers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--blue-background", action="store_true")
    args = parser.parse_args()
    if not 2 <= len(args.images) <= 5:
        parser.error("Provide two to five images")
    features = [read_features(path, blue_background=args.blue_background) for path in args.images]
    pairs = []
    for index in range(len(features)):
        for other in range(index + 1, len(features)):
            pairs.append({
                "a": args.images[index].name,
                "b": args.images[other].name,
                **pair_report(features[index], features[other]),
            })
    print(json.dumps({
        "pairs": pairs,
        "caveat": "Feature counts are tentative; no universal match threshold is established. Shared background and low texture can mislead.",
    }, indent=2))


if __name__ == "__main__":
    main()
