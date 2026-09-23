import numpy as np
import pytest

from veriview3d.camera_calibration import scale_intrinsics


def test_intrinsics_scale_for_pure_resize() -> None:
    matrix = np.array([[1000.0, 0, 400], [0, 1000, 300], [0, 0, 1]])
    scaled = scale_intrinsics(matrix, (800, 600), (400, 300))
    assert scaled.tolist() == [[500.0, 0.0, 200.0], [0.0, 500.0, 150.0], [0.0, 0.0, 1.0]]


def test_intrinsics_refuse_unmodeled_crop() -> None:
    with pytest.raises(ValueError, match="Aspect ratio changed"):
        scale_intrinsics(np.eye(3), (800, 600), (518, 518))
