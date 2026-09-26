"""Photo-only package boundaries and projection-preserving depth initialization."""

from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from veriview3d.capture_input import load_capture
from veriview3d.capture_initialization import (initialize_capture_hull, normalized_capture_bounds,
                                              project_capture_points, unproject_capture_depth)


def capture_zip(path, leaked=False, corrupt=False):
    stream = BytesIO()
    Image.new("RGB", (64, 80), "orange").save(stream, format="PNG")
    photo = stream.getvalue()
    rows = [{"file": f"photo_{i}.png", "photo_sha256": hashlib.sha256(photo).hexdigest(),
             "width": 64, "height": 80, "box_normalized": [0.1, 0.2, 0.9, 0.8],
             "box_xyxy": [6.3, 15.8, 56.7, 63.2]} for i in range(1, 5)]
    manifest = {"schema": "veriview3d.capture_foreground.v1", "prompt_mode": "box", "photos": rows,
                "reference_masks_packaged": False, "cameras_packaged": False, "heldout_images_packaged": False}
    if leaked:
        rows[0]["camera"] = np.eye(4).tolist()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("capture_manifest.json", json.dumps(manifest))
        for index in range(1, 5):
            archive.writestr(f"photo_{index}.png", b"changed" if corrupt and index == 1 else photo)


def test_capture_loader_accepts_only_frozen_photo_box_contract(tmp_path):
    package = tmp_path / "input.zip"
    capture_zip(package)
    manifest, images = load_capture(package)
    assert len(manifest["photos"]) == len(images) == 4
    assert images[0].shape == (80, 64, 3)
    capture_zip(package, leaked=True)
    with pytest.raises(ValueError, match="metadata"):
        load_capture(package)
    capture_zip(package, corrupt=True)
    with pytest.raises(ValueError, match="checksum"):
        load_capture(package)


def test_depth_unprojection_and_normalization_preserve_camera_pixels():
    y, x = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    depth = (2 + 0.01 * x + 0.04 * y)[None]
    views = np.array([[[1., 0., 0., 0.3], [0., 1., 0., -0.2], [0., 0., 1., 0.4]]])
    k = np.array([[[14., 0., 6.], [0., 13., 6.], [0., 0., 1.]]])
    points = unproject_capture_depth(depth, views, k)
    px, py, valid = project_capture_points(points.reshape(-1, 3), views[0], k[0], 12)
    np.testing.assert_array_equal(px, x.ravel())
    np.testing.assert_array_equal(py, y.ravel())
    assert valid.all()
    lower, upper, normalized, report = normalized_capture_bounds(points, depth, np.ones_like(depth),
                                                                 np.ones_like(depth, dtype=bool), views)
    assert np.all(lower < upper)
    transformed = (points.reshape(-1, 3) - report["raw_center"]) / report["raw_radius"]
    nx, ny, nvalid = project_capture_points(transformed, normalized[0], k[0], 12)
    np.testing.assert_array_equal(nx, px)
    np.testing.assert_array_equal(ny, py)
    np.testing.assert_array_equal(nvalid, valid)


def test_empty_hull_is_failure_and_valid_sampling_is_repeatable():
    views = np.array([np.eye(4)])
    views[0, 2, 3] = 3
    k = np.array([[[8., 0., 8.], [0., 8., 8.], [0., 0., 1.]]])
    images = np.full((1, 16, 16, 3), [255, 70, 10], dtype=np.uint8)
    masks = np.zeros((1, 16, 16), dtype=bool)
    with pytest.raises(ValueError, match="Insufficient silhouette"):
        initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    masks[:] = True
    a = initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    b = initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    assert a[2] == b[2] == 1000
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
