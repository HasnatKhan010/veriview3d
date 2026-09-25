"""Private local storage for one-object capture sessions."""

from __future__ import annotations

import os
from pathlib import Path
import re
import hashlib
import json
import math
from uuid import uuid4

import cv2

from .capture_quality import assess_photos
from .image_io import decode_oriented_8bit


SESSION_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 36_000_000


class CaptureSessionStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self) -> str:
        session_id = uuid4().hex
        (self.root / session_id).mkdir(mode=0o700)
        return session_id

    def _session_dir(self, session_id: str) -> Path:
        if not SESSION_ID.fullmatch(session_id):
            raise ValueError("Invalid session ID")
        directory = self.root / session_id
        if not directory.is_dir() or directory.is_symlink():
            raise FileNotFoundError("Capture session not found")
        return directory

    def photos(self, session_id: str) -> list[Path]:
        directory = self._session_dir(session_id)
        return sorted(directory.glob("photo_[1-5].png"))

    def photo_path(self, session_id: str, index: int) -> Path:
        directory = self._session_dir(session_id)
        if not 1 <= index <= 5:
            raise ValueError("Photo number must be between 1 and 5")
        path = directory / f"photo_{index}.png"
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError("Photo was not found")
        return path

    def add_photo(self, session_id: str, data: bytes) -> Path:
        directory = self._session_dir(session_id)
        encoded = self._normalized_png(data)
        for index in range(1, 6):
            destination = directory / f"photo_{index}.png"
            try:
                with destination.open("xb") as stream:
                    stream.write(encoded)
                return destination
            except FileExistsError:
                continue
        raise ValueError("Capture session already has five photos")

    @staticmethod
    def _normalized_png(data: bytes) -> bytes:
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Image must be nonempty and at most 15 MB")
        image = decode_oriented_8bit(data, max_pixels=MAX_IMAGE_PIXELS)
        encoded_ok, encoded = cv2.imencode(".png", image)
        if not encoded_ok:
            raise ValueError("Image could not be normalized to PNG")
        return encoded.tobytes()

    def replace_photo(self, session_id: str, index: int, data: bytes) -> Path:
        destination = self.photo_path(session_id, index)
        directory = destination.parent
        encoded = self._normalized_png(data)
        temporary = directory / f".{destination.name}.{uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
            os.replace(temporary, destination)
            (directory / f"box_{index}.json").unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def get_box(self, session_id: str, index: int) -> list[float] | None:
        photo = self.photo_path(session_id, index)
        path = photo.parent / f"box_{index}.json"
        if not path.is_file() or path.is_symlink():
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("photo_sha256") != hashlib.sha256(photo.read_bytes()).hexdigest():
            return None
        return saved["box"]

    def set_box(self, session_id: str, index: int, coordinates: object, expected_sha256: str) -> list[float]:
        photo = self.photo_path(session_id, index)
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("Expected a valid photo version")
        if (not isinstance(coordinates, list) or len(coordinates) != 4 or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) for value in coordinates)):
            raise ValueError("Box must contain four finite numbers")
        left, top, right, bottom = [float(value) for value in coordinates]
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1 and
                right - left >= 0.005 and bottom - top >= 0.005):
            raise ValueError("Box must enclose an area inside the photo")
        box = [left, top, right, bottom]
        current_sha256 = hashlib.sha256(photo.read_bytes()).hexdigest()
        if current_sha256 != expected_sha256:
            raise ValueError("Photo changed; reopen it before saving the box")
        saved = {"box": box, "photo_sha256": current_sha256}
        destination = photo.parent / f"box_{index}.json"
        temporary = photo.parent / f".{destination.name}.{uuid4().hex}.tmp"
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(saved, stream, allow_nan=False)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return box

    def quality_report(self, session_id: str) -> dict:
        report = assess_photos(self.photos(session_id), allow_partial=True)
        for photo in report["photos"]:
            photo["path"] = Path(photo["path"]).name
            index = int(Path(photo["path"]).stem.split("_")[1])
            photo["photo_sha256"] = hashlib.sha256(self.photo_path(session_id, index).read_bytes()).hexdigest()
            photo["box"] = self.get_box(session_id, index)
        return report

    def delete(self, session_id: str) -> None:
        directory = self._session_dir(session_id)
        for path in self.photos(session_id):
            path.unlink()
        for path in directory.glob("box_[1-5].json"):
            path.unlink()
        for temporary in directory.glob(".photo_[1-5].*.tmp"):
            temporary.unlink()
        for temporary in directory.glob(".box_[1-5].json.*.tmp"):
            temporary.unlink()
        directory.rmdir()
