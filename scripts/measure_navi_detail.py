"""Describe interior texture sharpness on the eight frozen NAVI rhino views.

The measures are diagnostic: noise and spikes can raise edge contrast without
making a reconstruction faithful. Use them alongside image scores and review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "navi_rhino" / "processed_v1"


def interior_detail(reference_rgba: np.ndarray, predicted_rgba: np.ndarray) -> dict:
    if reference_rgba.shape != predicted_rgba.shape or reference_rgba.shape != (512, 512, 4):
        raise ValueError("Expected two aligned 512-pixel RGBA views")
    mask = reference_rgba[:, :, 3] > 127
    interior = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0
    if interior.sum() < 100:
        raise ValueError("Too little reference foreground for texture diagnostic")
    reference_gray = cv2.cvtColor(reference_rgba[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    alpha = predicted_rgba[:, :, 3:4].astype(np.float32) / 255
    composite = predicted_rgba[:, :, :3].astype(np.float32) / 255 * alpha + (1 - alpha)
    predicted_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
    ref_lap = cv2.Laplacian(reference_gray, cv2.CV_32F, ksize=3)[interior]
    pred_lap = cv2.Laplacian(predicted_gray, cv2.CV_32F, ksize=3)[interior]
    ref_var = float(np.var(ref_lap))
    pred_var = float(np.var(pred_lap))
    if ref_var <= 1e-10:
        raise ValueError("Reference interior has no measurable edge contrast")
    ref_centered = ref_lap - ref_lap.mean()
    pred_centered = pred_lap - pred_lap.mean()
    denominator = float(np.linalg.norm(ref_centered) * np.linalg.norm(pred_centered))
    correlation = float(np.dot(ref_centered, pred_centered) / denominator) if denominator > 1e-10 else 0.0
    return {
        "reference_laplacian_variance": round(ref_var, 7),
        "predicted_laplacian_variance": round(pred_var, 7),
        "edge_contrast_ratio": round(pred_var / ref_var, 5),
        "edge_alignment_correlation": round(correlation, 5),
        "interior_pixels": int(interior.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=3000)
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    prediction_dir = args.output_dir / f"step_{args.step:04}"
    cases = []
    for frame_id in manifest["heldout_ids"]:
        reference = cv2.imread(str(DATA / "rgba" / f"{frame_id:03}.png"), cv2.IMREAD_UNCHANGED)
        predicted = cv2.imread(str(prediction_dir / f"r_{frame_id:03}.png"), cv2.IMREAD_UNCHANGED)
        if reference is None or predicted is None:
            raise FileNotFoundError(f"Missing aligned view {frame_id}")
        # cv2 reads BGRA; the grayscale conversion below only needs BGR order.
        row = interior_detail(reference, predicted)
        cases.append({"frame_id": frame_id, **row})
    result = {
        "description": "Interior 11x11-eroded-mask Laplacian contrast and aligned edge correlation; descriptive only",
        "step": args.step,
        "per_view": cases,
        "mean_edge_contrast_ratio": round(float(np.mean([row["edge_contrast_ratio"] for row in cases])), 5),
        "mean_edge_alignment_correlation": round(float(np.mean([row["edge_alignment_correlation"] for row in cases])), 5),
    }
    destination = args.output_dir / f"detail_step_{args.step:04}.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("mean_edge_contrast_ratio", "mean_edge_alignment_correlation")}, indent=2))


if __name__ == "__main__":
    main()
