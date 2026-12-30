"""Local diagnostics on fixed crops of NAVI references. Never used for fitting."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Bounding boxes (left, top, right, bottom) around the visible lettering or legs.
CROPS = {
    "flower": {
        4: (286, 263, 360, 317),
        9: (151, 219, 212, 285),
        12: (145, 201, 226, 249),
        19: (329, 226, 377, 290),
    },
    "rhino": {
        17: (188, 197, 275, 264),
        18: (177, 206, 345, 290),
        23: (222, 207, 300, 274),
        25: (210, 235, 351, 290),
        29: (196, 228, 316, 282),
        30: (201, 249, 323, 315),
    },
}


def letters(ref, pred):
    """Evaluate detail on a fixed interior, including missing model coverage."""
    valid = cv2.erode((ref[:, :, 3] > 127).astype("uint8"), np.ones((9, 9), "uint8")) > 0

    def features(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
        edges = (cv2.Canny(blurred, 40, 90, L2gradient=True) > 0) & valid
        high = gray.astype(float) - cv2.GaussianBlur(gray.astype(float), (9, 9), 1.5)
        return edges, high[valid]

    a, x = features(ref[:, :, :3])
    rgb = pred[:, :, :3].astype("int16") + 255 - pred[:, :, 3:]
    b, y = features(rgb.clip(0, 255).astype("uint8"))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def near(first, second):
        hit = cv2.dilate(second.astype("uint8"), disk) > 0
        return float((first & hit).sum() / max(1, first.sum()))

    precision, recall = near(b, a), near(a, b)
    return {
        "edge_f1": 2 * precision * recall / max(precision + recall, 1e-8),
        "contrast_ratio": float(np.linalg.norm(y) / max(np.linalg.norm(x), 1e-8)),
        "detail_mae": float(np.abs(x - y).mean()),
    }


def legs(ref, pred, box):
    a, b = ref[:, :, 3] > 127, pred[:, :, 3] > 127
    closed = cv2.morphologyEx(a.astype("uint8"), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
    gap = (closed > 0) & (cv2.distanceTransform((~a).astype("uint8"), cv2.DIST_L2, 5) > 2)
    x, y, right, bottom = box
    a, b, gap = (mask[y:bottom, x:right] for mask in (a, b, gap))
    return {
        "iou": float((a & b).sum() / (a | b).sum()),
        "gap": int(gap.sum()), "blocked": int((gap & b).sum()),
        "missing": int((a & ~b).sum()), "extra": int((~a & b).sum()),
    }


def score(label):
    results = ROOT / "results"
    trial = json.loads((results / "joint" / (label + ".json")).read_text())
    output = {"crops": CROPS}
    for case, boxes in CROPS.items():
        folder = results / ("multiview" if case == "rhino" else "focal_trial") / case / "refs"
        output[case] = {}
        for method in trial["variants"]:
            rows = {}
            for idx, box in boxes.items():
                name = f"r_{idx:03}.png"
                with Image.open(folder / name) as ref, Image.open(
                    results / "joint" / case / method / name
                ) as pred:
                    if case == "rhino":
                        rows[name] = legs(np.asarray(ref), np.asarray(pred), box)
                    else:
                        rows[name] = letters(np.asarray(ref.crop(box)), np.asarray(pred.crop(box)))
            output[case][method] = rows
            values = np.array([list(row.values()) for row in rows.values()])
            print(case, method, values.mean(0).round(4), flush=True)
    (ROOT / "evidence" / (label + "_crops.json")).write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import sys

    score(sys.argv[1])
