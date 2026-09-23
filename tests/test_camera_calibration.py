from pathlib import Path

import cv2
import numpy as np
import pytest

from veriview3d.camera_calibration import calibrate_checkerboard, scale_intrinsics


def test_intrinsics_scale_for_pure_resize() -> None:
    matrix = np.array([[1000.0, 0, 400], [0, 1000, 300], [0, 0, 1]])
    scaled = scale_intrinsics(matrix, (800, 600), (400, 300))
    assert scaled.tolist() == [[500.0, 0.0, 200.0], [0.0, 500.0, 150.0], [0.0, 0.0, 1.0]]


def test_intrinsics_refuse_unmodeled_crop() -> None:
    with pytest.raises(ValueError, match="Aspect ratio changed"):
        scale_intrinsics(np.eye(3), (800, 600), (518, 518))


def test_calibration_recovers_focal_from_consistent_checkerboard_views(tmp_path: Path) -> None:
    square_px = 60
    board = np.full((7 * square_px, 10 * square_px), 255, np.uint8)
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                board[row*square_px:(row+1)*square_px, column*square_px:(column+1)*square_px] = 0
    known_k = np.array([[750.0, 0, 500.0], [0, 750.0, 375.0], [0, 0, 1]])
    paths = []
    for index in range(10):
        rotation, _ = cv2.Rodrigues(np.array([
            0.13 * np.sin(index * 0.7),
            0.16 * np.cos(index * 0.8),
            0.08 * np.sin(index * 0.5),
        ]))
        translation = np.array([[-100 + 20 * np.sin(index * 1.1)],
                                [-70 + 17 * np.cos(index * 0.9)],
                                [470 + 35 * np.sin(index * 0.6)]])
        homography = known_k @ np.column_stack([
            rotation[:, :2] * (25 / square_px), translation
        ])
        image = cv2.warpPerspective(board, homography, (1000, 750), borderValue=255)
        path = tmp_path / f"board_{index:02d}.png"
        assert cv2.imwrite(str(path), image)
        paths.append(path)
    result = calibrate_checkerboard(paths, columns=9, rows=6, square_size_mm=25)
    assert len(result["used_images"]) >= 8
    assert abs(result["camera_matrix"][0][0] - 750) < 10
    assert result["overall_reprojection_rms_px"] < 0.2
