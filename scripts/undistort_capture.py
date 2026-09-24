"""Undistort capture photos using a checkerboard calibration report."""

import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.camera_calibration import undistort_with_calibration  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "undistorted")
    args = parser.parse_args()
    report = json.loads(args.calibration.read_text(encoding="utf-8"))
    paths = sorted(path for path in args.image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        parser.error("No JPG or PNG photos found")
    destinations = [args.output_dir / (path.stem + ".png") for path in paths]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Two input photos have the same name before the extension")
    existing = [destination for destination in destinations if destination.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite {existing[0]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for path, destination in zip(paths, destinations):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        corrected, k = undistort_with_calibration(image, report)
        if not cv2.imwrite(str(destination), corrected):
            raise RuntimeError(f"Cannot save {destination}")
        saved.append({
            "file": destination.name,
            "image_size_wh": [int(corrected.shape[1]), int(corrected.shape[0])],
            "effective_camera_matrix": k.tolist(),
        })
    manifest = {
        "source_calibration": str(args.calibration.resolve()),
        "effective_distortion_coefficients": [0, 0, 0, 0, 0],
        "images": saved,
        "note": "No crop was applied; each image entry has the K for its exact size",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(saved)} undistorted images and manifest to {args.output_dir}")


if __name__ == "__main__":
    main()
