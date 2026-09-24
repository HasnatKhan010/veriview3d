"""Package only the frozen NAVI pilot crops for a private Kaggle GPU run."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "hasnatkhan010/veriview3d-navi-rhino-v1"


def main() -> None:
    source = ROOT / "data" / "navi_rhino" / "processed_v1"
    manifest = json.loads((source / "manifest.json").read_text())
    output = ROOT / "data" / "navi_rhino" / "kaggle_upload"
    output.mkdir(parents=True, exist_ok=True)
    for frame_id in manifest["input_ids"] + manifest["heldout_ids"]:
        for kind in ("white", "rgba"):
            shutil.copyfile(source / kind / f"{frame_id:03}.png", output / f"{kind}_{frame_id:03}.png")
    shutil.copyfile(source / "manifest.json", output / "manifest.json")
    (output / "dataset-metadata.json").write_text(json.dumps({
        "title": "VeriView3D Private NAVI Rhino Pilot",
        "id": DATASET_ID,
        "licenses": [{"name": "unknown"}],
        "description": "Private research-only 512-pixel crops of 12 frames from Google's official NAVI v1.0 schleich_african_black_rhino multiview-08-pixel_4xl scene. Original source: https://github.com/google/navi. Dataset redistribution terms not asserted. Contains four frozen inputs, eight unseen references, masks in RGBA alpha, and camera/crop metadata.",
    }, indent=2))
    print(f"Prepared {len(manifest['input_ids']) + len(manifest['heldout_ids'])} private pilot frames at {output}")


if __name__ == "__main__":
    main()
