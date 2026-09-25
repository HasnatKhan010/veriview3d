"""Behavior checks for errors and duplicate capture."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from veriview3d.capture_quality import assess_photos  # noqa: E402


def _write(path: Path, image: np.ndarray) -> Path:
    assert cv2.imwrite(str(path), image)
    return path


def test_duplicate_and_bright_image_are_reported(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    textured = rng.integers(0, 256, (800, 800, 3), dtype=np.uint8)
    first = _write(tmp_path / "first.png", textured)
    duplicate = _write(tmp_path / "duplicate.png", textured.copy())
    bright = _write(tmp_path / "bright.png", np.full((800, 800, 3), 255, np.uint8))
    other = _write(tmp_path / "other.png", 255 - textured)

    report = assess_photos([first, duplicate, bright, other])

    assert report["status"] == "review"
    assert "visually_similar_to_photo_1" in report["photos"][1]["warnings"]
    assert "large_bright_region" in report["photos"][2]["warnings"]
    assert "different angle" in " ".join(report["photos"][1]["actions"])
    assert "glare" in " ".join(report["photos"][2]["actions"])
    assert "replace" in report["next_step"]


def test_invalid_count_and_unreadable_photo_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="four or five"):
        assess_photos([])
    paths = [tmp_path / f"missing_{i}.jpg" for i in range(4)]
    with pytest.raises(OSError):
        assess_photos(paths)


def test_transparent_background_is_not_dark_exposure(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    foreground = rng.integers(30, 220, (400, 400, 3), dtype=np.uint8)
    rgba = np.zeros((800, 800, 4), dtype=np.uint8)
    rgba[200:600, 200:600, :3] = foreground
    rgba[200:600, 200:600, 3] = 255
    paths = [_write(tmp_path / f"alpha_{i}.png", rgba) for i in range(4)]

    report = assess_photos(paths)

    assert report["photos"][0]["foreground_fraction"] == 0.25
    assert report["photos"][0]["dark_fraction"] < 0.01
    assert "large_dark_region" not in report["photos"][0]["warnings"]


def test_standalone_checker_uses_displayed_phone_orientation(tmp_path: Path) -> None:
    source = Image.new("RGB", (40, 80), (90, 120, 150))
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "phone.jpg"
    source.save(path, exif=exif)

    report = assess_photos([path] * 4)

    assert report["photos"][0]["width"] == 80
    assert report["photos"][0]["height"] == 40


def test_standalone_checker_rejects_16_bit_photo(tmp_path: Path) -> None:
    path = tmp_path / "high_depth.png"
    Image.fromarray(np.full((32, 32), 1024, dtype=np.uint16)).save(path)

    with pytest.raises(ValueError, match="8-bit"):
        assess_photos([path] * 4)
