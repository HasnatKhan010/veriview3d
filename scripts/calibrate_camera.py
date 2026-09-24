"""Calibrate a camera from checkerboard photos in a local folder."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.camera_calibration import calibrate_checkerboard  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--columns", type=int, required=True, help="inner corner columns")
    parser.add_argument("--rows", type=int, required=True, help="inner corner rows")
    parser.add_argument("--square-mm", type=float, required=True, help="printed square edge in mm")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "camera_calibration.json")
    args = parser.parse_args()
    paths = sorted(path for path in args.image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    report = calibrate_checkerboard(
        paths, columns=args.columns, rows=args.rows, square_size_mm=args.square_mm
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Used {len(report['used_images'])} photos; RMS {report['overall_reprojection_rms_px']} px")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
