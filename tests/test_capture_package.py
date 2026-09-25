import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from veriview3d.capture_package import SCHEMA, build_foreground_package
from veriview3d.session_store import CaptureSessionStore


def _photo(value: int) -> bytes:
    pixels = np.full((96, 128, 3), value, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    return encoded.tobytes()


def _ready_session(tmp_path: Path) -> tuple[CaptureSessionStore, str]:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    for index in range(1, 5):
        store.add_photo(session_id, _photo(index * 40))
        version = store.quality_report(session_id)["photos"][-1]["photo_sha256"]
        store.set_box(session_id, index, [0.1, 0.2, 0.9, 0.8], version)
    return store, session_id


def test_package_contains_only_coherent_photos_boxes_and_manifest(tmp_path: Path) -> None:
    store, session_id = _ready_session(tmp_path)
    output = tmp_path / "out" / "capture.zip"
    manifest = build_foreground_package(store, session_id, output)
    second_output = tmp_path / "out" / "same-input.zip"
    build_foreground_package(store, session_id, second_output)
    assert hashlib.sha256(output.read_bytes()).digest() == hashlib.sha256(second_output.read_bytes()).digest()
    assert manifest["schema"] == SCHEMA
    assert len(manifest["photos"]) == 4
    assert manifest["reference_masks_packaged"] is False
    assert manifest["cameras_packaged"] is False
    with ZipFile(output) as archive:
        assert archive.namelist() == ["capture_manifest.json", *(f"photo_{i}.png" for i in range(1, 5))]
        assert json.loads(archive.read("capture_manifest.json")) == manifest
        for row in manifest["photos"]:
            assert hashlib.sha256(archive.read(row["file"])).hexdigest() == row["photo_sha256"]
            np.testing.assert_allclose(row["box_xyxy"], [12.7, 19.0, 114.3, 76.0])
    validator = Path(__file__).resolve().parents[1] / "kaggle" / "capture_foreground" / "run.py"
    checked = subprocess.run([sys.executable, str(validator), "--validate-only", str(output)],
                             capture_output=True, text=True, check=True)
    assert json.loads(checked.stdout) == {"valid": True, "photos": 4, "schema": SCHEMA}
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    with ZipFile(output) as archive:
        archive.extractall(unpacked)
    checked_directory = subprocess.run([sys.executable, str(validator), "--validate-only", str(unpacked)],
                                       capture_output=True, text=True, check=True)
    assert json.loads(checked_directory.stdout) == {"valid": True, "photos": 4, "schema": SCHEMA}


def test_package_rejects_missing_or_stale_box_without_partial_output(tmp_path: Path) -> None:
    store, session_id = _ready_session(tmp_path)
    output = tmp_path / "capture.zip"
    (store.root / session_id / "box_4.json").unlink()
    with pytest.raises(ValueError, match="Photo 4 needs an object box"):
        build_foreground_package(store, session_id, output)
    assert not output.exists()
    old_version = store.quality_report(session_id)["photos"][0]["photo_sha256"]
    store.replace_photo(session_id, 1, _photo(210))
    (store.root / session_id / "box_1.json").write_text(
        json.dumps({"box": [0.1, 0.2, 0.9, 0.8], "photo_sha256": old_version}), encoding="utf-8")
    with pytest.raises(ValueError, match="Photo 1 changed"):
        build_foreground_package(store, session_id, output)
    assert not output.exists()


def test_package_requires_four_or_five_consecutive_usable_photos(tmp_path: Path) -> None:
    store = CaptureSessionStore(tmp_path / "sessions")
    session_id = store.create()
    store.add_photo(session_id, _photo(20))
    with pytest.raises(ValueError, match="four or five"):
        build_foreground_package(store, session_id, tmp_path / "capture.zip")
    store, session_id = _ready_session(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        build_foreground_package(store, session_id, store.root / "inside.zip")
