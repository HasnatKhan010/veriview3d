"""Geometry checks for the real-object crop and camera convention."""

import numpy as np
import pytest

from veriview3d.navi_preprocess import (
    cropped_intrinsics,
    quaternion_to_rotation,
    square_crop_bounds,
)


def test_crop_preserves_pinhole_projection() -> None:
    focal = 3024.0
    width, height = 4032, 3024
    left, top, side, out = 1000, 400, 2000, 512
    camera_point = np.array([14.0, -28.0, 259.0])
    full = np.array([
        focal * camera_point[0] / camera_point[2] + width / 2,
        focal * camera_point[1] / camera_point[2] + height / 2,
    ])
    k = cropped_intrinsics(focal, width, height, left, top, side, out)
    cropped = k[:2, :2] @ (camera_point[:2] / camera_point[2]) + k[:2, 2]
    np.testing.assert_allclose(cropped, (full - [left, top]) * out / side)


def test_crop_contains_mask_near_image_edge() -> None:
    mask = np.zeros((120, 200), dtype=np.uint8)
    mask[10:50, 2:62] = 1
    left, top, side = square_crop_bounds(mask, 1.5)
    assert left <= 2 and 61 < left + side
    assert top <= 10 and 49 < top + side
    with pytest.raises(ValueError, match="nonempty"):
        square_crop_bounds(np.zeros_like(mask))


def test_navi_quaternion_rotation() -> None:
    np.testing.assert_allclose(quaternion_to_rotation([1, 0, 0, 0]), np.eye(3))
    with pytest.raises(ValueError, match="quaternion"):
        quaternion_to_rotation([0, 0, 0, 0])
