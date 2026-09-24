"""Private local storage for one-object capture sessions."""

from __future__ import annotations

from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from .capture_quality import assess_photos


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
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Image must be nonempty and at most 15 MB")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim not in (2, 3):
            raise ValueError("Input is not a readable image")
        height, width = image.shape[:2]
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError("Decoded image exceeds 36 million pixels")
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("Only grayscale, RGB and RGBA images are supported")
        encoded_ok, encoded = cv2.imencode(".png", image)
        if not encoded_ok:
            raise ValueError("Image could not be normalized to PNG")
        for index in range(1, 6):
            destination = directory / f"photo_{index}.png"
            try:
                with destination.open("xb") as stream:
                    stream.write(encoded.tobytes())
                return destination
            except FileExistsError:
                continue
        raise ValueError("Capture session already has five photos")

    def quality_report(self, session_id: str) -> dict:
        report = assess_photos(self.photos(session_id), allow_partial=True)
        for photo in report["photos"]:
            photo["path"] = Path(photo["path"]).name
        return report

    def delete(self, session_id: str) -> None:
        directory = self._session_dir(session_id)
        for path in self.photos(session_id):
            path.unlink()
        directory.rmdir()
