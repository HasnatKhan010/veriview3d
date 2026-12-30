"""Evaluation only. Align independently predicted rigs to the input camera centers."""

import json

import numpy as np
from prepare_focal_trial import (
    CASES,
    ROOT,
    camera,
    camera_centers,
    camera_in_source_coordinates,
    fit_similarity,
)
from prepare_multiview import OUT
from scipy.spatial.transform import Rotation
from veriview3d.evaluation_alignment import pairwise_rotation_error


def annotations(case):
    if case == "rhino":
        source = ROOT / "data/navi_rhino/multiview-08-pixel_4xl"
    else:
        spec, dataset = CASES[case]
        split = json.loads((ROOT / "benchmarks" / (spec + ".json")).read_text())
        source = (
            ROOT / "data" / dataset / split.get("object_id", split.get("object")) / split["scene"]
        )
    return {
        int(row["filename"].split(".")[0]): row
        for row in json.loads((source / "annotations.json").read_text())
    }


def align(views, case, split, initial=None):
    rows = annotations(case)
    inputs, reserved = split["inputs"], split["reserved"]
    if (
        len(set(inputs + reserved)) != len(inputs) + 8
        or len(reserved) != 8
        or len(views) != len(inputs)
    ):
        raise ValueError("Invalid split")
    truth = np.stack([camera(rows[idx])[0] for idx in inputs])
    reference = camera_centers(truth)
    predicted = camera_centers(views)
    scale, rot, p, t = fit_similarity(predicted, reference)
    rotation_error = (views[:, :, :3] @ rot) @ truth[:, :3, :3].transpose(0, 2, 1)
    angles = np.degrees(Rotation.from_matrix(rotation_error).magnitude())
    rms = np.sqrt(
        np.mean(np.linalg.norm(scale * (predicted - p) @ rot + t - reference, axis=1) ** 2)
    )
    metrics = {
        "mean_angle_deg": float(angles.mean()),
        "center_rms_ratio": float(rms / np.linalg.norm(reference - t, axis=1).mean()),
    }
    if initial is not None:
        # Hold the initial alignment fixed to isolate orientation changes from
        # the change in coordinate frame caused by refitting camera centers.
        _, original_rot, _, _ = fit_similarity(camera_centers(initial), reference)
        fixed = (views[:, :, :3] @ original_rot) @ truth[:, :3, :3].transpose(0, 2, 1)
        metrics["fixed_frame_deg"] = float(np.degrees(Rotation.from_matrix(fixed).magnitude()).mean())
        metrics["pairwise_deg"] = pairwise_rotation_error(views[:, :, :3], truth[:, :3, :3])
    poses = []
    for idx in reserved:
        v, k = camera(rows[idx])
        frame = camera_in_source_coordinates(v, scale, rot, p, t)
        poses.append({"frame_id": idx, "view": frame.tolist(), "intrinsic": k.tolist()})
    return metrics, poses


if __name__ == "__main__":
    split = json.loads((OUT / "split.json").read_text())
    predicted = json.loads((OUT / "predicted.json").read_text())
    scores, poses = {}, {}
    for key, info in predicted.items():
        case = key.split("_")[0]
        scores[key], poses[key] = align(np.array(info["views"]), case, split[case])
        scores[key]["focal_px"] = info["focal"]
    for case in ("box", "flower"):
        original = np.load(ROOT / "results/focal_trial" / (case + ".npz"))
        scores[case + "_vggt"], _ = align(original["views"].astype(float), case, split[case])
    archived = ROOT / "results/navi_rhino/vggt_kaggle/navi_rhino_vggt_report.json"
    report = json.loads(archived.read_text())
    views = report["variants"]["original_background"]["predicted_world_to_camera_opencv"]
    scores["rhino_vggt"], _ = align(np.asarray(views)[:, :3], "rhino", split["rhino"])
    (OUT / "evaluation.json").write_text(json.dumps(poses, allow_nan=False))
    (OUT / "camera_errors.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    for key, item in scores.items():
        print(key, round(item["mean_angle_deg"], 3), round(item["center_rms_ratio"], 4))
