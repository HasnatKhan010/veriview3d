"""Private local storage for one-object capture sessions."""

from __future__ import annotations

import os
from pathlib import Path
import re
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
        directory = self._session_dir(session_id)
        if not 1 <= index <= 5:
            raise ValueError("Photo number must be between 1 and 5")
        destination = directory / f"photo_{index}.png"
        if not destination.is_file() or destination.is_symlink():
            raise FileNotFoundError("Photo to replace was not found")
        encoded = self._normalized_png(data)
        temporary = directory / f".{destination.name}.{uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def quality_report(self, session_id: str) -> dict:
        report = assess_photos(self.photos(session_id), allow_partial=True)
        for photo in report["photos"]:
            photo["path"] = Path(photo["path"]).name
        return report

    def delete(self, session_id: str) -> None:
        directory = self._session_dir(session_id)
        for path in self.photos(session_id):
            path.unlink()
        for temporary in directory.glob(".photo_[1-5].*.tmp"):
            temporary.unlink()
        directory.rmdir()
