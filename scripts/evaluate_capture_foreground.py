"""Verify capture-package SAM 2 output; score masks only with optional local references."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
CHECKPOINT_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def evaluate(package: Path, outputs: Path, references: list[Path] | None = None,
             uploaded_package: Path | None = None) -> dict:
    with ZipFile(package) as archive:
        manifest_bytes = archive.read("capture_manifest.json")
        manifest = json.loads(manifest_bytes)
        rows = manifest["photos"]
        if (manifest["schema"] != "veriview3d.capture_foreground.v1" or
                archive.namelist() != ["capture_manifest.json"] + [f"photo_{i}.png" for i in range(1, len(rows) + 1)]):
            raise ValueError("Unexpected capture package")
        for row in rows:
            if hashlib.sha256(archive.read(row["file"])).hexdigest() != row["photo_sha256"]:
                raise ValueError("Packaged photo checksum differs")
    if uploaded_package is not None:
        with ZipFile(package) as current, ZipFile(uploaded_package) as uploaded:
            if (current.namelist() != uploaded.namelist() or
                    any(current.read(name) != uploaded.read(name) for name in current.namelist())):
                raise ValueError("Local and uploaded packages have different content")
    run_bytes = (outputs / "capture_foreground_report.json").read_bytes()
    run = json.loads(run_bytes)
    if (run["status"] != "ok" or run["schema"] != manifest["schema"] or
            run["input_manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest() or
            run["sam2_source_commit"] != SAM2_COMMIT or run["checkpoint_sha256"] != CHECKPOINT_SHA256 or
            run["model_config"] != MODEL_CONFIG or run["precision"] != "float32" or run["seed"] != 2026 or
            any(run[key] is not False for key in
                ("reference_masks_used", "cameras_used", "heldout_images_used")) or
            len(run["photos"]) != len(rows)):
        raise ValueError("GPU report differs from pinned capture protocol")
    if references is not None and len(references) != len(rows):
        raise ValueError("Provide one local reference mask per photo")
    measurements = []
    for index, (photo, outcome) in enumerate(zip(rows, run["photos"], strict=True), 1):
        if (outcome["file"] != photo["file"] or outcome["photo_sha256"] != photo["photo_sha256"] or
                outcome["mask_file"] != f"photo_{index}_mask.png"):
            raise ValueError(f"Output photo {index} does not match the input package")
        mask_path = outputs / outcome["mask_file"]
        if hashlib.sha256(mask_path.read_bytes()).hexdigest() != outcome["mask_sha256"]:
            raise ValueError(f"Output mask {index} checksum differs")
        with Image.open(mask_path) as image:
            if image.mode != "L" or image.size != (photo["width"], photo["height"]):
                raise ValueError(f"Output mask {index} mode or dimensions differ")
            grayscale = np.asarray(image)
        if not np.isin(grayscale, [0, 255]).all():
            raise ValueError(f"Output mask {index} is not binary")
        predicted = grayscale > 0
        if abs(float(predicted.mean()) - outcome["foreground_fraction"]) > 1e-7:
            raise ValueError(f"Output mask {index} fraction differs from GPU report")
        row = {"photo": index, "photo_sha256": photo["photo_sha256"],
               "mask_sha256": outcome["mask_sha256"],
               "predicted_iou_score": outcome["predicted_iou_score"],
               "predicted_area_fraction": round(float(predicted.mean()), 6)}
        if references is not None:
            reference_path = references[index - 1]
            with Image.open(reference_path) as image:
                if image.size != (photo["width"], photo["height"]):
                    raise ValueError(f"Reference mask {index} dimensions differ")
                reference = np.asarray(image) > 0
            intersection = int(np.count_nonzero(predicted & reference))
            union = int(np.count_nonzero(predicted | reference))
            if union == 0 or not reference.any():
                raise ValueError("Empty reference mask")
            row.update({"reference_mask_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                        "iou": round(intersection / union, 6),
                        "precision": round(intersection / int(predicted.sum()), 6) if predicted.any() else 0.0,
                        "recall": round(intersection / int(reference.sum()), 6)})
        measurements.append(row)
    report = {"input_package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
              "gpu_report_sha256": hashlib.sha256(run_bytes).hexdigest(),
              "checkpoint_sha256": CHECKPOINT_SHA256, "gpu": run["gpu"],
              "total_seconds": run["total_seconds"],
              "peak_pytorch_allocated_vram_gb": run["peak_pytorch_allocated_vram_gb"],
              "photos": measurements, "reference_masks_supplied_locally": references is not None}
    if uploaded_package is not None:
        report["uploaded_package_sha256"] = hashlib.sha256(uploaded_package.read_bytes()).hexdigest()
        report["uploaded_package_content_matches"] = True
    if references is not None:
        report["mean_iou"] = round(float(np.mean([row["iou"] for row in measurements])), 6)
        report["minimum_iou"] = min(row["iou"] for row in measurements)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--references", nargs="+", type=Path)
    parser.add_argument("--uploaded-package", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = evaluate(args.package, args.outputs, args.references, args.uploaded_package)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
