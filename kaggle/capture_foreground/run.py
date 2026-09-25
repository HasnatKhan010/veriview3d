"""Run pinned SAM 2.1 Tiny on a private VeriView3D capture ZIP.

On Kaggle, attach exactly one private dataset containing the ZIP and enable GPU
and Internet. For a local structural check, run --validate-only PATH_TO_ZIP.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve
import zipfile

import numpy as np
from PIL import Image


SCHEMA = "veriview3d.capture_foreground.v1"
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
CHECKPOINT_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
MAX_MEMBER_BYTES = 150_000_000
MAX_TOTAL_BYTES = 600_000_000


def _load_capture(names: list[str], sizes: list[int], read_file) -> tuple[dict, list[np.ndarray]]:
    """Validate one ZIP or extracted Kaggle dataset without reading extra files."""
    if len(names) not in (5, 6) or len(names) != len(set(names)):
        raise ValueError("Expected one manifest and four or five photos")
    if any(size > MAX_MEMBER_BYTES for size in sizes) or sum(sizes) > MAX_TOTAL_BYTES:
        raise ValueError("Capture package exceeds the size limit")
    manifest = json.loads(read_file("capture_manifest.json"))
    rows = manifest.get("photos")
    if (manifest.get("schema") != SCHEMA or manifest.get("prompt_mode") != "box" or
            not isinstance(rows, list) or len(rows) not in (4, 5) or
            any(manifest.get(key) is not False for key in
                ("reference_masks_packaged", "cameras_packaged", "heldout_images_packaged"))):
        raise ValueError("Invalid capture foreground manifest")
    expected_names = ["capture_manifest.json"] + [f"photo_{i}.png" for i in range(1, len(rows) + 1)]
    if set(names) != set(expected_names) or [row.get("file") for row in rows] != expected_names[1:]:
        raise ValueError("Unexpected package filenames or order")
    images = []
    for row in rows:
        content = read_file(row["file"])
        if hashlib.sha256(content).hexdigest() != row.get("photo_sha256"):
            raise ValueError(f"Photo checksum mismatch: {row['file']}")
        with Image.open(BytesIO(content)) as image:
            if image.format != "PNG" or image.size != (row.get("width"), row.get("height")):
                raise ValueError(f"Photo format or dimensions differ: {row['file']}")
            if min(image.size) < 64 or image.width * image.height > 36_000_000:
                raise ValueError("Photo dimensions outside capture limits")
            images.append(np.asarray(image.convert("RGB")))
        box = row.get("box_xyxy")
        normalized = row.get("box_normalized")
        if (not isinstance(box, list) or len(box) != 4 or
                not isinstance(normalized, list) or len(normalized) != 4 or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) for value in box + normalized) or
                not (0 <= normalized[0] < normalized[2] <= 1 and
                     0 <= normalized[1] < normalized[3] <= 1) or
                not (0 <= box[0] < box[2] <= row["width"] - 1 and
                     0 <= box[1] < box[3] <= row["height"] - 1)):
            raise ValueError(f"Invalid object box: {row['file']}")
        expected = [normalized[0] * (row["width"] - 1), normalized[1] * (row["height"] - 1),
                    normalized[2] * (row["width"] - 1), normalized[3] * (row["height"] - 1)]
        if any(abs(a - b) > 1e-5 for a, b in zip(box, expected)):
            raise ValueError(f"Pixel box differs from normalized box: {row['file']}")
    return manifest, images


def load_capture_zip(path: Path) -> tuple[dict, list[np.ndarray]]:
    with zipfile.ZipFile(path) as archive:
        return _load_capture(archive.namelist(), [item.file_size for item in archive.infolist()], archive.read)


def load_capture_directory(path: Path) -> tuple[dict, list[np.ndarray]]:
    entries = list(path.iterdir())
    if any(not item.is_file() or item.is_symlink() for item in entries):
        raise ValueError("Unexpected folder or symlink in capture dataset")
    return _load_capture([item.name for item in entries], [item.stat().st_size for item in entries],
                         lambda name: (path / name).read_bytes())


def manifest_bytes(path: Path) -> bytes:
    if path.is_dir():
        return (path / "capture_manifest.json").read_bytes()
    with zipfile.ZipFile(path) as archive:
        return archive.read("capture_manifest.json")


def run_gpu(path: Path) -> None:
    import torch

    started = time.perf_counter()
    manifest, images = load_capture_directory(path) if path.is_dir() else load_capture_zip(path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    np.random.seed(2026)
    torch.manual_seed(2026)
    work = Path("/kaggle/working")
    temp = Path("/kaggle/temp/veriview3d_capture_sam2")
    temp.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hydra-core==1.3.2", "iopath==0.1.10"], check=True)
    source_zip = temp / "sam2.zip"
    urlretrieve(f"https://github.com/facebookresearch/sam2/archive/{SAM2_COMMIT}.zip", source_zip)
    with zipfile.ZipFile(source_zip) as archive:
        archive.extractall(temp)
    sys.path.insert(0, str(temp / f"sam2-{SAM2_COMMIT}"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    checkpoint = temp / "sam2.1_hiera_tiny.pt"
    urlretrieve(CHECKPOINT_URL, checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("SAM 2 checkpoint checksum mismatch")
    predictor = SAM2ImagePredictor(
        build_sam2(MODEL_CONFIG, str(checkpoint), device="cuda", apply_postprocessing=False),
        max_hole_area=0, max_sprinkle_area=0,
    )
    torch.cuda.reset_peak_memory_stats(0)
    outcomes = []
    for index, (row, rgb) in enumerate(zip(manifest["photos"], images), 1):
        beginning = time.perf_counter()
        with torch.inference_mode():
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(
                box=np.asarray(row["box_xyxy"], dtype=np.float32), multimask_output=False)
        torch.cuda.synchronize()
        if masks.shape != (1, row["height"], row["width"]) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid model output for photo {index}")
        mask_path = work / f"photo_{index}_mask.png"
        Image.fromarray(masks[0].astype(np.uint8) * 255).save(mask_path)
        outcomes.append({"file": row["file"], "photo_sha256": row["photo_sha256"],
                         "mask_file": mask_path.name,
                         "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                         "predicted_iou_score": float(scores[0]),
                         "foreground_fraction": float(masks[0].mean()),
                         "inference_seconds": round(time.perf_counter() - beginning, 3)})
        print(json.dumps({"photo": index, "predicted_iou_score": outcomes[-1]["predicted_iou_score"]}), flush=True)
    report = {"status": "ok", "schema": SCHEMA,
              "input_manifest_sha256": hashlib.sha256(manifest_bytes(path)).hexdigest(),
              "sam2_source_commit": SAM2_COMMIT, "checkpoint_sha256": CHECKPOINT_SHA256,
              "model_config": MODEL_CONFIG, "precision": "float32", "seed": 2026,
              "reference_masks_used": False, "cameras_used": False, "heldout_images_used": False,
              "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
              "total_seconds": round(time.perf_counter() - started, 3),
              "peak_pytorch_allocated_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
              "photos": outcomes}
    (work / "capture_foreground_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "photos"}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", type=Path)
    args = parser.parse_args()
    if args.validate_only:
        manifest, images = (load_capture_directory(args.validate_only) if args.validate_only.is_dir()
                            else load_capture_zip(args.validate_only))
        print(json.dumps({"valid": True, "photos": len(images), "schema": manifest["schema"]}))
        return
    manifests = list(Path("/kaggle/input").rglob("capture_manifest.json"))
    zips = list(Path("/kaggle/input").rglob("*.zip"))
    if len(manifests) + len(zips) != 1:
        raise ValueError("Attach exactly one private capture package to this Kaggle kernel")
    run_gpu(manifests[0].parent if manifests else zips[0])


if __name__ == "__main__":
    main()
