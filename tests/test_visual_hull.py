from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_visual_hull import project, project_opencv  # noqa: E402


def test_opengl_projection_axes_and_behind_camera() -> None:
    points = np.array([[0, 0, -1], [0.5, 0, -1], [0, 0.5, -1], [0, 0, 1]])
    x, y, valid = project(points, np.eye(4), focal=100, size=200)
    assert x[:3].tolist() == [100, 150, 100]
    assert y[:3].tolist() == [100, 100, 50]
    assert valid.tolist() == [True, True, True, False]


def test_opencv_projection_axes_and_behind_camera() -> None:
    points = np.array([[0, 0, 1], [0.5, 0, 1], [0, 0.5, 1], [0, 0, -1]])
    world_to_camera = np.column_stack([np.eye(3), np.zeros(3)])
    intrinsics = np.array([[100, 0, 100], [0, 100, 100], [0, 0, 1]])
    x, y, valid = project_opencv(points, world_to_camera, intrinsics, size=200)
    assert x[:3].tolist() == [100, 150, 100]
    assert y[:3].tolist() == [100, 100, 150]
    assert valid.tolist() == [True, True, True, False]
