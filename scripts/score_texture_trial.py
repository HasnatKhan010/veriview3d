"""Measure whether texture edges agree with reserved photographs."""

import json

import cv2
import numpy as np
from PIL import Image
from prepare_texture_trial import CASES, ROOT, SOURCE, TARGET
from score_detail_trial import contrast, measure


def edge_scores(reference, rendered):
    """Count coincident interior edges within two pixels, in both directions."""
    if reference.shape != rendered.shape or reference.ndim != 3 or reference.shape[2] != 4:
        raise ValueError("Expected matching RGBA images")
    inside = cv2.erode((reference[:, :, 3] > 127).astype("uint8"), np.ones((11, 11), "uint8"))
    ref = reference[:, :, :3]
    pred = np.clip(rendered[:, :, :3].astype("int16") + 255 - rendered[:, :, 3:], 0, 255).astype(
        "uint8"
    )

    def edges(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return (cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 40, 90, L2gradient=True) > 0) & (
            inside > 0
        )

    truth, observed = edges(ref), edges(pred)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def fraction(a, b):
        near = cv2.dilate(b.astype("uint8"), disk) > 0
        return float((a & near).sum() / max(1, a.sum()))

    p, r = fraction(observed, truth), fraction(truth, observed)
    return {"edge_precision": p, "edge_recall": r, "edge_f1": 2 * p * r / max(p + r, 1e-10)}


def score(group="texture"):
    split = json.loads((SOURCE / "split.json").read_text())
    report = json.loads((TARGET / (group + ".json")).read_text())
    for case, (variant, _) in CASES.items():
        refs = (SOURCE if case == "rhino" else ROOT / "results/focal_trial") / case / "refs"
        folder = TARGET / case
        methods = {
            "texture": ["baseline", "aligned", "detail", "both"],
            "texture_high": ["native", "native_aligned", "native_detail", "native_both"],
            "texture_guided": ["guided", "selective"],
        }[group]
        results = measure(folder, refs, ids=split[case]["reserved"], methods=methods)
        for method, item in results.items():
            rows = item["per_view"]
            item["mean"]["contrast_ratio"] = contrast(folder / method, refs, rows)
            for row in rows:
                photo = np.array(Image.open(refs / row["image"]))
                render = np.array(Image.open(folder / method / row["image"]))
                original = np.array(Image.open(folder / "baseline" / row["image"]))
                # GPU accumulation order can round a few coverage values by one byte level.
                delta = np.abs(original[:, :, 3].astype(np.int16) - render[:, :, 3])
                if delta.max() > 1 or np.count_nonzero(delta) > 4:
                    raise ValueError("Changed geometry or opacity")
                row["alpha_rounding_pixels"] = int(np.count_nonzero(delta))
                extra = edge_scores(photo, render)
                row.update(extra)
            for key in extra:
                item["mean"][key] = float(np.mean([row[key] for row in rows]))
            print(
                case,
                method,
                *[
                    round(item["mean"][k], 6)
                    for k in (
                        "foreground_psnr_db",
                        "ssim",
                        "gradient_mae",
                        "contrast_ratio",
                        "edge_precision",
                        "edge_recall",
                        "edge_f1",
                    )
                ],
                flush=True,
            )
        report[case].update(source=variant, split=split[case], metrics=results)
    (ROOT / "evidence" / (group + "_trial.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import sys

    score(*sys.argv[1:])
