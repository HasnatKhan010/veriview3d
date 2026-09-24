"""Geometry checks for the NAVI held-out point renderer."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_navi_points import fit_similarity, render_points  # noqa: E402


def test_similarity_recovers_scale_and_rotation() -> None:
    predicted = np.asarray([[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5], [0.0, -1.0, 2.0], [3.0, 0.0, -1.0]])
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = 2.5 * predicted @ rotation + np.asarray([4.0, -3.0, 2.0])
    scale, recovered_rotation, source_mean, target_mean = fit_similarity(predicted, target)
    aligned = scale * (predicted - source_mean) @ recovered_rotation + target_mean
    assert np.allclose(aligned, target, atol=1e-10)
    assert np.isclose(scale, 2.5)


def test_nearer_point_occludes_farther_point() -> None:
    xyz = np.asarray([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]])
    rgb = np.asarray([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    k = np.asarray([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]])
    rendered = render_points(xyz, rgb, np.eye(4), k, size=32, radius=1)
    assert rendered[16, 16].tolist() == [0, 0, 255, 255]  # Near red point in BGRA order.
    assert rendered[0, 0].tolist() == [0, 0, 0, 0]
