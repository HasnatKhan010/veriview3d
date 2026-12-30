import numpy as np
import pytest

from veriview3d.evaluation_alignment import camera_in_source_coordinates, pairwise_rotation_error


def test_similarity_camera_preserves_projection_and_depth_scale():
    angle = .67
    q = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    p, t, scale = np.array([.3, -.2, .7]), np.array([1., 2., -1.]), 2.8
    view = np.eye(4)
    view[:3, :3] = q.T
    view[:3, 3] = [.1, -.2, 8.]
    x = np.random.default_rng(42).uniform(-.5, .5, (100, 3))
    target = scale * (x - p) @ q + t
    source_view = camera_in_source_coordinates(view, scale, q, p, t)
    camera_target = target @ view[:3, :3].T + view[:3, 3]
    camera_source = x @ source_view[:3, :3].T + source_view[:3, 3]
    np.testing.assert_allclose(camera_target, scale * camera_source, atol=1e-12)
    np.testing.assert_allclose(camera_target[:, :2] / camera_target[:, 2:], camera_source[:, :2] / camera_source[:, 2:], atol=1e-12)


@pytest.mark.parametrize('scale,rotation', [(0, np.eye(3)), (-1, np.eye(3)), (1, np.diag([-1, 1, 1])), (1, np.eye(3) * 2)])
def test_reject_invalid_alignment(scale, rotation):
    with pytest.raises(ValueError):
        camera_in_source_coordinates(np.eye(4), scale, rotation, np.zeros(3), np.zeros(3))


def test_relative_rotations_ignore_common_world_rotation():
    from scipy.spatial.transform import Rotation

    rig = Rotation.from_euler("y", [[10], [70], [90], [210]], degrees=True).as_matrix()
    world = Rotation.from_euler("x", 57, degrees=True).as_matrix()
    estimate = rig @ world
    assert pairwise_rotation_error(estimate, rig) == pytest.approx(0, abs=1e-10)
    # Three of the six unordered pairs involve this camera.
    estimate[2] = Rotation.from_euler("z", 8, degrees=True).as_matrix() @ estimate[2]
    assert pairwise_rotation_error(estimate, rig) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        pairwise_rotation_error(estimate[:1], rig[:1])
    with pytest.raises(ValueError):
        pairwise_rotation_error(-estimate, rig)
