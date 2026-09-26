"""Strict photo-and-box package reader shared by local and GPU capture jobs."""

from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

CAPTURE_SCHEMA = "veriview3d.capture_foreground.v1"
MAX_CAPTURE_MEMBER = 150_000_000
MAX_CAPTURE_TOTAL = 600_000_000


def read_capture(names, sizes, read_file):
    if len(names) not in (5, 6) or len(names) != len(set(names)):
        raise ValueError("Expected one manifest and four or five photos")
    if any(size > MAX_CAPTURE_MEMBER for size in sizes) or sum(sizes) > MAX_CAPTURE_TOTAL:
        raise ValueError("Capture package exceeds size limits")
    if "capture_manifest.json" not in names:
        raise ValueError("Capture manifest missing")
    metadata = read_file("capture_manifest.json")
    if len(metadata) > 65_536:
        raise ValueError("Capture manifest too large")
    manifest = json.loads(metadata)
    keys = {"schema", "prompt_mode", "photos", "reference_masks_packaged", "cameras_packaged", "heldout_images_packaged"}
    if not isinstance(manifest, dict) or set(manifest) != keys:
        raise ValueError("Unexpected capture metadata fields")
    rows = manifest["photos"]
    if (manifest["schema"] != CAPTURE_SCHEMA or manifest["prompt_mode"] != "box" or
            not isinstance(rows, list) or len(rows) not in (4, 5) or
            any(manifest[key] is not False for key in ("reference_masks_packaged", "cameras_packaged", "heldout_images_packaged"))):
        raise ValueError("Photo-only capture contract differs")
    expected = ["capture_manifest.json"] + [f"photo_{index}.png" for index in range(1, len(rows) + 1)]
    if set(names) != set(expected):
        raise ValueError("Unexpected capture filenames")
    images = []
    row_keys = {"file", "photo_sha256", "width", "height", "box_normalized", "box_xyxy"}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != row_keys or row["file"] != f"photo_{index}.png":
            raise ValueError("Unexpected photo metadata or order")
        width, height = row["width"], row["height"]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (width, height)) or min(width, height) < 64 or width * height > 36_000_000:
            raise ValueError("Photo dimensions outside capture limits")
        content = read_file(row["file"])
        if hashlib.sha256(content).hexdigest() != row["photo_sha256"]:
            raise ValueError(f"Photo checksum mismatch: {row['file']}")
        with Image.open(BytesIO(content)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError("Photo format or dimensions differ")
            images.append(np.asarray(image.convert("RGB")))
        box, normalized = row["box_xyxy"], row["box_normalized"]
        if (not isinstance(box, list) or not isinstance(normalized, list) or len(box) != 4 or len(normalized) != 4 or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in box + normalized) or
                not (0 <= normalized[0] < normalized[2] <= 1 and 0 <= normalized[1] < normalized[3] <= 1)):
            raise ValueError("Invalid photo object box")
        expected_box = [normalized[0] * (width - 1), normalized[1] * (height - 1),
                        normalized[2] * (width - 1), normalized[3] * (height - 1)]
        if any(abs(a - b) > 1e-5 for a, b in zip(box, expected_box)):
            raise ValueError("Pixel box differs from normalized box")
    return manifest, images


def load_capture(path):
    path = Path(path)
    if path.is_dir():
        entries = list(path.iterdir())
        if any(not item.is_file() or item.is_symlink() for item in entries):
            raise ValueError("Unexpected directory or symlink in capture input")
        return read_capture([item.name for item in entries], [item.stat().st_size for item in entries],
                            lambda name: (path / name).read_bytes())
    with zipfile.ZipFile(path) as archive:
        return read_capture(archive.namelist(), [item.file_size for item in archive.infolist()], archive.read)


def capture_manifest_hash(path):
    path = Path(path)
    if path.is_dir():
        data = (path / "capture_manifest.json").read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            data = archive.read("capture_manifest.json")
    return hashlib.sha256(data).hexdigest()
