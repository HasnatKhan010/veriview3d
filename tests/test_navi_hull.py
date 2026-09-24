"""Check that NAVI silhouette carving uses the camera and mask together."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_hull import carve  # noqa: E402


def test_carve_keeps_only_points_projected_inside_foreground() -> None:
    grid = np.asarray([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.0, -2.0]], dtype=np.float32)
    k = np.asarray([[20.0, 0.0, 16.0], [0.0, 20.0, 16.0], [0.0, 0.0, 1.0]])
    mask = np.zeros((32, 32), dtype=bool)
    mask[16, 16] = True
    hull = carve(grid, [(np.eye(4), k, mask)], predicted_alignment=None)
    np.testing.assert_array_equal(hull, grid[:1])
