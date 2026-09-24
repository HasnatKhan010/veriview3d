from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_point_splat import render_points  # noqa: E402


def test_point_renderer_places_front_point_and_culls_back_point() -> None:
    xyz = np.array([[0, 0, -2], [0, 0, 2]], dtype=np.float64)
    rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    rendered = render_points(xyz, rgb, np.eye(4), focal=100, size=100, point_radius=1)
    assert rendered[50, 50].tolist() == [0, 0, 255, 255]  # BGRA red
    assert int((rendered[:, :, 3] > 0).sum()) == 5
