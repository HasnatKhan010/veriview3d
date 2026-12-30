"""Local evaluation only. Keep the reserved rig frozen in the starting world frame."""

import json

import cv2
import numpy as np
from align_multiview import align
from PIL import Image
from prepare_texture_trial import CASES, ROOT, SOURCE
from score_detail_trial import contrast, measure
from score_texture_trial import edge_scores

TARGET = ROOT / "results/joint"


def gap_scores(reference, result):
    """Count wrongly filled background pockets and missing foreground at 512px."""
    mask = reference[:, :, 3] > 127
    rendered = result[:, :, 3] > 127
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
    closed = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    distance = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    gaps = (closed > 0) & (distance > 2)
    return {
        "gap_pixels": int(gaps.sum()),
        "filled_gap_pixels": int((rendered & gaps).sum()),
        "false_positive_pixels": int((rendered & ~mask).sum()),
        "missing_pixels": int((~rendered & mask).sum()),
        "foreground_pixels": int(mask.sum()),
    }


def score(label="joint"):
    cv2.setNumThreads(1)
    report = json.loads((TARGET / (label + ".json")).read_text())
    split = json.loads((SOURCE / "split.json").read_text())
    report["split"] = split
    predicted = json.loads((SOURCE / "predicted.json").read_text())
    for case, (start, mode) in CASES.items():
        initial = np.asarray(predicted[f"{case}_{mode}"]["views"])
        refs = (SOURCE if case == "rhino" else ROOT / "results/focal_trial") / case / "refs"
        folder = TARGET / case
        if set(report[case]) != set(report["variants"]):
            raise ValueError("Incomplete trial")
        measurements = measure(
            folder, refs, ids=split[case]["reserved"], methods=list(report["variants"])
        )
        for name, metrics in measurements.items():
            rows = metrics["per_view"]
            metrics["mean"]["contrast_ratio"] = contrast(folder / name, refs, rows)
            for row in rows:
                reference = np.array(Image.open(refs / row["image"]))
                result = np.array(Image.open(folder / name / row["image"]))
                scores = edge_scores(reference, result)
                scores.update(gap_scores(reference, result))
                row.update(scores)
            for key in scores:
                metrics["mean"][key] = float(np.mean([row[key] for row in rows]))
            entry = report[case][name]
            # The alignment here diagnoses poses only. Its fitted transform never affects images.
            camera, _ = align(np.asarray(entry.pop("views")), case, split[case], initial=initial)
            entry.update(source=start, camera=camera, metrics=metrics)
            print(
                case,
                name,
                *(
                    round(metrics["mean"][key], 5)
                    for key in (
                        "foreground_psnr_db",
                        "silhouette_iou",
                        "ssim",
                        "edge_f1",
                        "gradient_mae",
                    )
                ),
                round(camera["mean_angle_deg"], 3),
                round(camera["pairwise_deg"], 3),
                round(camera["center_rms_ratio"] * 100, 3),
                sum(row["filled_gap_pixels"] for row in rows),
                flush=True,
            )
    (ROOT / "evidence" / (label + "_trial.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import sys

    score(*sys.argv[1:])
