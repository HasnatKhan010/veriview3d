"""Score the NAVI known-camera Gaussian run at both frozen checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.evaluation import evaluate_premultiplied_directory, json_safe_metrics  # noqa: E402

DATA = ROOT / "data" / "navi_rhino" / "processed_v1"
DEFAULT_OUTPUT = ROOT / "results" / "navi_rhino" / "gsplat_kaggle"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    run = json.loads((output / "navi_rhino_gsplat_report.json").read_text(encoding="utf-8"))
    if manifest["input_ids"] != run["input_ids"] or manifest["heldout_ids"] != run["heldout_ids"]:
        raise ValueError("Gaussian job differs from the frozen NAVI split")
    reference = output / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    for frame_id in manifest["heldout_ids"]:
        shutil.copyfile(DATA / "rgba" / f"{frame_id:03}.png", reference / f"r_{frame_id:03}.png")
    report = {
        "dataset": "NAVI v1.0 African black rhino multiview-08-pixel_4xl",
        "input_ids": manifest["input_ids"],
        "heldout_ids": manifest["heldout_ids"],
        "method": run.get("strategy", "20,000 fixed-count Gaussians initialized from a four-mask visual hull"),
        "input_camera_source": run.get("input_camera_source", "annotated poses and intrinsics"),
        "oracle_assumptions": run["oracle_inputs"],
        "heldout_rgb_masks_used_for_training": False,
        "render_rgb_semantics": "gsplat premultiplied RGB; white composite = RGB + 1 - alpha",
        "training_resolution": run["train_resolution"],
        "gpu": run["gpu"],
        "checkpoints": {},
    }
    for step in (500, 3000):
        folder = output / f"step_{step:04}"
        if str(step) not in run["checkpoints"]:
            raise ValueError(f"Missing recorded checkpoint {step}")
        metrics = json_safe_metrics(evaluate_premultiplied_directory(reference, folder))
        report["checkpoints"][str(step)] = {
            "training": run["checkpoints"][str(step)],
            "metrics": metrics,
        }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({step: entry["metrics"]["mean"] for step, entry in report["checkpoints"].items()}, indent=2))


if __name__ == "__main__":
    main()
