import numpy as np
import pytest

from veriview3d.evidence import point_view_support


def test_mask_occlusion_and_camera_view() -> None:
    # The second point is behind the first at the same pixel. The third is
    # outside the foreground mask; the fourth is behind the camera.
    xyz = np.array([[0, 0, 1], [0, 0, 2], [-0.5, 0, 1], [0, 0, -1]])
    cameras = np.stack([np.column_stack((np.eye(3), np.zeros(3)))] * 2)
    cameras[1, 0, 3] = -1  # Shift the second camera to change the rays.
    k = np.stack([np.array([[4, 0, 2], [0, 4, 2], [0, 0, 1]])] * 2)
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    masks = [mask, np.ones((5, 5), dtype=bool)]
    result = point_view_support(xyz, cameras, k, masks)
    assert result[:, 0].tolist() == [True, False, False, False]
    assert result[0, 1] == False  # It moves outside the second image.
    assert result[1, 1] == True  # It is no longer hidden by the first point.


def test_invalid_input_rejected() -> None:
    xyz = np.array([[0, 0, 1]])
    camera = np.eye(4)[None, :]
    k = np.eye(3)[None, :]
    with pytest.raises(ValueError, match="mask"):
        point_view_support(xyz, camera, k, [])
    with pytest.raises(ValueError, match="relative_depth_tolerance"):
        point_view_support(xyz, camera, k, [np.ones((4, 4))], relative_depth_tolerance=-0.1)
