"""Score all private GPU renders against frozen local held-out RGBA images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.evaluation import compare_premultiplied_rgba, json_safe_metrics  # noqa: E402

SPEC = ROOT / "benchmarks" / "synthetic_appearance_transfer_v1.json"
DEFAULT_GPU = ROOT / "results" / "synthetic_appearance_transfer" / "gpu_v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-dir", type=Path, default=DEFAULT_GPU)
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    run = json.loads((args.gpu_dir / "appearance_transfer_report.json").read_text(encoding="utf-8"))
    if run["spec"] != spec or run["overall_status"] != "ok" or run["heldout_images_mounted"]:
        raise ValueError("GPU run differs from frozen protocol or mounted held-out images")
    if set(run["scenes"]) != set(spec["scenes"]):
        raise ValueError("GPU scene set differs from frozen protocol")
    keys = ("psnr_db", "foreground_psnr_db", "ssim", "silhouette_iou")
    evaluation = {
        "source_commit": spec["source_commit"],
        "input_dataset": spec["input_dataset"],
        "gpu": run["gpu"],
        "heldout_images_mounted_in_training_job": False,
        "render_rgb_semantics": "gsplat premultiplied RGB; white composite = RGB + 1 - alpha",
        "scenes": {},
    }
    for scene, ids in spec["scenes"].items():
        variants = run["scenes"][scene]
        if set(variants) != set(spec["variants"]):
            raise ValueError(f"GPU variants differ for {scene}")
        scene_result = {}
        for variant in spec["variants"]:
            row = variants[variant]
            if row["status"] != "ok" or row["input_ids"] != ids or row["heldout_ids"] != spec["heldout_ids"]:
                raise ValueError(f"Incomplete GPU variant {scene} {variant}")
            expected_files = [f"{scene}_{variant}_r_{frame_id:03}.png" for frame_id in spec["heldout_ids"]]
            if row["render_files"] != expected_files:
                raise ValueError(f"GPU render file list differs for {scene} {variant}")
            per_view = []
            for frame_id, name in zip(spec["heldout_ids"], expected_files):
                reference = ROOT / "data" / "nerf_synthetic_policy" / scene / "train" / f"r_{frame_id}.png"
                prediction = args.gpu_dir / "renders" / name
                per_view.append({"frame_id": frame_id, **compare_premultiplied_rgba(reference, prediction)})
            mean = {key: round(float(np.mean([case[key] for case in per_view])), 5) for key in keys}
            scene_result[variant] = {"mean": mean, "per_view": per_view,
                                     "training_seconds": row["training_seconds"],
                                     "peak_pytorch_allocated_vram_gb": row["peak_pytorch_allocated_vram_gb"]}
        known = scene_result["annotated_input_cameras"]["mean"]
        estimated = scene_result["vggt_input_cameras"]["mean"]
        scene_result["estimated_minus_annotated"] = {
            key: round(estimated[key] - known[key], 5) for key in keys
        }
        known_views = scene_result["annotated_input_cameras"]["per_view"]
        estimated_views = scene_result["vggt_input_cameras"]["per_view"]
        if [row["frame_id"] for row in known_views] != [row["frame_id"] for row in estimated_views]:
            raise ValueError(f"Held-out view order differs for {scene}")
        scene_result["paired_heldout_differences"] = [
            {"frame_id": baseline["frame_id"], **{
                key: round(candidate[key] - baseline[key], 5) for key in keys
            }}
            for baseline, candidate in zip(known_views, estimated_views)
        ]
        evaluation["scenes"][scene] = scene_result
    evaluation["macro_scene_mean"] = {
        variant: {key: round(float(np.mean([evaluation["scenes"][scene][variant]["mean"][key]
                                               for scene in spec["scenes"]])), 5) for key in keys}
        for variant in spec["variants"]
    }
    evaluation = json_safe_metrics(evaluation)
    (args.gpu_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({scene: {variant: row[variant]["mean"] for variant in spec["variants"]}
                      for scene, row in evaluation["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()
