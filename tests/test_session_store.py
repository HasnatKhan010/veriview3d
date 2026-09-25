from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from veriview3d.session_store import CaptureSessionStore


def _png_bytes(value: int = 127) -> bytes:
    image = np.full((32, 32, 3), value, np.uint8)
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
    store.replace_photo(session_id, 5, _png_bytes(210))
    assert len(store.photos(session_id)) == 5
    assert int(cv2.imread(str(paths[-1]))[0, 0, 0]) == 210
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


def test_replacing_one_photo_preserves_order_and_original_on_failure(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    first = store.add_photo(session_id, _png_bytes(40))
    second = store.add_photo(session_id, _png_bytes(120))
    before = first.read_bytes()
    with pytest.raises(ValueError, match="readable image"):
        store.replace_photo(session_id, 1, b"broken image")
    assert first.read_bytes() == before
    with pytest.raises(ValueError, match="between 1 and 5"):
        store.replace_photo(session_id, 0, _png_bytes())
    with pytest.raises(FileNotFoundError, match="not found"):
        store.replace_photo(session_id, 3, _png_bytes())

    replaced = store.replace_photo(session_id, 1, _png_bytes(220))
    assert replaced == first
    assert [path.name for path in store.photos(session_id)] == ["photo_1.png", "photo_2.png"]
    assert int(cv2.imread(str(first))[0, 0, 0]) == 220
    assert int(cv2.imread(str(second))[0, 0, 0]) == 120
    assert not list(first.parent.glob("*.tmp"))
    store.delete(session_id)


def test_session_reports_awaiting_more_photos(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    assert store.quality_report(session_id)["photo_count"] == 0
    store.add_photo(session_id, _png_bytes())
    report = store.quality_report(session_id)
    assert report["status"] == "awaiting_more_photos"
    assert report["photo_count"] == 1
    assert report["photos"][0]["path"] == "photo_1.png"


@pytest.mark.parametrize("orientation", [2, 6])
def test_session_applies_phone_exif_orientation_before_discarding_metadata(
    tmp_path: Path, orientation: int,
) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    pixels = np.zeros((24, 40, 3), dtype=np.uint8)
    pixels[:, :20] = (240, 20, 30)
    pixels[:12, 20:] = (10, 220, 40)
    pixels[12:, 20:] = (30, 40, 220)
    source = Image.fromarray(pixels)
    exif = Image.Exif()
    exif[274] = orientation
    encoded = BytesIO()
    source.save(encoded, format="JPEG", quality=95, exif=exif)

    with Image.open(BytesIO(encoded.getvalue())) as reopened:
        expected = np.asarray(ImageOps.exif_transpose(reopened).convert("RGB"))
    saved = store.add_photo(session_id, encoded.getvalue())

    with Image.open(saved) as normalized:
        assert normalized.size == (expected.shape[1], expected.shape[0])
        np.testing.assert_array_equal(np.asarray(normalized), expected)
        assert normalized.getexif().get(274) is None


def test_session_rejects_16_bit_image_instead_of_silently_truncating(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    source = Image.fromarray(np.full((16, 16), 1024, dtype=np.uint16))
    encoded = BytesIO()
    source.save(encoded, format="PNG")

    with pytest.raises(ValueError, match="8-bit"):
        store.add_photo(session_id, encoded.getvalue())
    assert store.photos(session_id) == []


def test_session_keeps_png_transparency_for_capture_report(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    pixels = np.zeros((800, 800, 4), dtype=np.uint8)
    pixels[200:600, 200:600, :3] = (170, 80, 40)
    pixels[200:600, 200:600, 3] = 255
    encoded = BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG")

    saved = store.add_photo(session_id, encoded.getvalue())

    with Image.open(saved) as normalized:
        assert normalized.mode == "RGBA"
        assert normalized.getpixel((0, 0))[3] == 0
    report = store.quality_report(session_id)
    assert report["photos"][0]["foreground_fraction"] == 0.25
