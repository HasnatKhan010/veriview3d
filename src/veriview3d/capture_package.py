"""Build a private, photo-only package for box-prompt foreground inference."""

from __future__ import annotations

from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from PIL import Image

from .session_store import CaptureSessionStore


SCHEMA = "veriview3d.capture_foreground.v1"


def _validated_box(value: object) -> list[float]:
    if (not isinstance(value, list) or len(value) != 4 or
            any(isinstance(item, bool) or not isinstance(item, (int, float)) or
                not math.isfinite(item) for item in value)):
        raise ValueError("Every photo needs a valid object box")
    left, top, right, bottom = [float(item) for item in value]
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1 and
            right - left >= 0.005 and bottom - top >= 0.005):
        raise ValueError("Object box must enclose an area inside its photo")
    return [left, top, right, bottom]


def _write_member(archive: ZipFile, name: str, content: bytes) -> None:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_STORED
    info.external_attr = 0o600 << 16
    archive.writestr(info, content)


def build_foreground_package(store: CaptureSessionStore, session_id: str, output: Path) -> dict:
    """Export 4–5 coherent photo/box pairs without masks, cameras or held-out views."""
    photos = store.photos(session_id)
    if len(photos) not in (4, 5):
        raise ValueError("Add exactly four or five photos before export")
    if [photo.name for photo in photos] != [f"photo_{i}.png" for i in range(1, len(photos) + 1)]:
        raise ValueError("Photo slots must be consecutive")
    output = Path(output).resolve()
    if output.suffix.lower() != ".zip" or output.is_relative_to(store.root):
        raise ValueError("Choose a ZIP path outside the capture-session directory")

    rows = []
    snapshots = []
    for index, photo in enumerate(photos, 1):
        photo = store.photo_path(session_id, index)
        image_bytes = photo.read_bytes()
        digest = hashlib.sha256(image_bytes).hexdigest()
        box_path = photo.parent / f"box_{index}.json"
        if not box_path.is_file() or box_path.is_symlink():
            raise ValueError(f"Photo {index} needs an object box")
        saved = json.loads(box_path.read_text(encoding="utf-8"))
        if saved.get("photo_sha256") != digest:
            raise ValueError(f"Photo {index} changed after its box was saved")
        box = _validated_box(saved.get("box"))
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format != "PNG":
                raise ValueError(f"Photo {index} is not a normalized PNG")
            width, height = image.size
        if min(width, height) < 64:
            raise ValueError(f"Photo {index} must be at least 64 pixels on each axis")
        pixel_box = [box[0] * (width - 1), box[1] * (height - 1),
                     box[2] * (width - 1), box[3] * (height - 1)]
        rows.append({"file": photo.name, "photo_sha256": digest, "width": width,
                     "height": height, "box_normalized": box, "box_xyxy": pixel_box})
        snapshots.append((photo.name, image_bytes))

    manifest = {"schema": SCHEMA, "prompt_mode": "box", "photos": rows,
                "reference_masks_packaged": False, "cameras_packaged": False,
                "heldout_images_packaged": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            _write_member(archive, "capture_manifest.json",
                          (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
            for name, image_bytes in snapshots:
                _write_member(archive, name, image_bytes)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest
