from pathlib import Path

import cv2
import numpy as np
import pytest

from veriview3d.session_store import CaptureSessionStore


def _png_bytes() -> bytes:
    image = np.full((32, 32, 3), 127, np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_session_stores_at_most_five_normalized_photos_and_deletes(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    assert len(session_id) == 32
    paths = [store.add_photo(session_id, _png_bytes()) for _ in range(5)]
    assert [path.name for path in paths] == [f"photo_{i}.png" for i in range(1, 6)]
    with pytest.raises(ValueError, match="five photos"):
        store.add_photo(session_id, _png_bytes())
    store.delete(session_id)
    with pytest.raises(FileNotFoundError):
        store.photos(session_id)


def test_session_rejects_invalid_image_and_path_traversal(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    with pytest.raises(ValueError, match="readable image"):
        store.add_photo(session_id, b"not an image")
    assert store.photos(session_id) == []
    with pytest.raises(ValueError, match="Invalid session ID"):
        store.photos("../other")


def test_session_reports_awaiting_more_photos(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    assert store.quality_report(session_id)["photo_count"] == 0
    store.add_photo(session_id, _png_bytes())
    report = store.quality_report(session_id)
    assert report["status"] == "awaiting_more_photos"
    assert report["photo_count"] == 1
    assert report["photos"][0]["path"] == "photo_1.png"
