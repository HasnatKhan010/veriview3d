"""Package private VGGT outputs for the NAVI estimated-camera Gaussian trial."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "hasnatkhan010/veriview3d-navi-rhino-vggt-v1"


def main() -> None:
    source = ROOT / "results" / "navi_rhino" / "vggt_kaggle"
    output = ROOT / "data" / "navi_rhino" / "vggt_kaggle_upload"
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((source / "navi_rhino_vggt_report.json").read_text(encoding="utf-8"))
    if report["input_ids"] != [6, 13, 14, 22]:
        raise ValueError("VGGT outputs differ from frozen NAVI inputs")
    shutil.copyfile(source / "navi_rhino_vggt_report.json", output / "navi_rhino_vggt_report.json")
    shutil.copyfile(source / "rhino_original_background.ply", output / "rhino_original_background.ply")
    (output / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Rhino VGGT Outputs",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only derived VGGT output from official NAVI v1.0 rhino scene: four input-camera predictions and filtered points. Original dataset: https://github.com/google/navi. Do not publish before verifying dataset/model terms.",
    }, indent=2), encoding="utf-8")
    print(f"Prepared private derived VGGT inputs at {output}")


if __name__ == "__main__":
    main()
