"""CPU checks for gap carving and foreground preservation."""

import numpy as np
import pytest

from experiments.mask_gaps import gap_clearance, trim_gaps


def fork_mask():
    mask = np.zeros((100, 100), dtype=bool)
    mask[15:85, 20:80] = True
    mask[35:, 44:56] = False
    return mask


def test_gap_field_leaves_exterior_and_silhouette_band_alone():
    mask = fork_mask()
    field = gap_clearance(mask, radius=12, padding=2)
    assert field[55, 50] < 0
    assert field[55, 44] > 0
    assert field[55, 10] > 0
    assert (field[mask] > 0).all()
    # A smaller disk rounds the inner corners but cannot span the opening.
    assert gap_clearance(mask, radius=3, padding=0)[55, 50] > 0
    solid = mask.copy()
    solid[35:85, 44:56] = True
    assert (gap_clearance(solid, radius=12, padding=0) > 0).all()
    with pytest.raises(ValueError):
        gap_clearance(mask, radius=2, padding=3)


def test_trim_respects_camera_visibility_and_keeps_original_data():
    mask = fork_mask()
    points = np.zeros(6, dtype=[("xyz", "f4", 3), ("id", "i4")])
    points["id"] = np.arange(len(points))
    points["xyz"] = [
        [50, 55, 1], [35, 55, 1], [51, 30, 1], [50, 55, -1], [120, 55, 1], [12, 55, 1]
    ]
    data = {"masks": mask[None], "prior": np.eye(3)[None]}
    cameras = np.eye(3, 4)[None]
    trimmed = trim_gaps(points, data, cameras, radius=12)
    assert trimmed["id"].tolist() == [1, 2, 3, 4, 5]
    guarded = trim_gaps(points, data, cameras, radius=12, outside=6)
    assert guarded["id"].tolist() == [1, 2, 3, 4]
    assert points["id"].tolist() == list(range(6))
    with pytest.raises(ValueError, match="entire surface"):
        trim_gaps(points[:1], data, cameras, radius=12)
    with pytest.raises(ValueError, match="outer mask"):
        trim_gaps(points, data, cameras, outside=-1)
