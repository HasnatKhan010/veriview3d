"""Known binary fixtures check independent camera/point decoding conventions."""
import importlib.util
from pathlib import Path
import struct
import numpy as np

spec = importlib.util.spec_from_file_location('standard_validator', Path(__file__).parents[1]/'scripts/validate_standard_gsplat.py')
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


def test_colmap_extrinsic_inverse_and_camera_parameters(tmp_path):
    path = tmp_path/'cameras.bin'
    path.write_bytes(struct.pack('<QiiQQ4d', 1, 7, 1, 980, 545, 800, 810, 490, 272.5))
    width, height, intrinsic = validator.read_camera_model(path)[7]
    assert (width, height) == (980,545)
    np.testing.assert_array_equal(intrinsic, [[800,0,490],[0,810,272.5],[0,0,1]])
    path = tmp_path/'images.bin'
    q = 2**-.5
    # 90-degree Z rotation and nonzero translation exercise the inverse signs.
    path.write_bytes(struct.pack('<Qi7di', 1, 12, q, 0, 0, q, 1, 2, 3, 7)+b'view.jpg\0'+struct.pack('<Q',0))
    cid, camera = validator.read_camera_poses(path)['view.jpg']
    assert cid == 7
    np.testing.assert_allclose(camera[:3,3], [-2,1,-3], atol=1e-12)
    np.testing.assert_allclose(camera[:3,:3], [[0,1,0],[-1,0,0],[0,0,1]], atol=1e-12)


def test_points_skip_variable_observation_tracks(tmp_path):
    payload = struct.pack('<Q',2)
    payload += struct.pack('<Q3d3BdQ2i', 8, 1,2,3, 10,20,30, .1, 1, 12,13)
    payload += struct.pack('<Q3d3BdQ', 9, 4,5,6, 40,50,60, .2, 0)
    path = tmp_path/'points3D.bin'
    path.write_bytes(payload)
    positions, colors = validator.read_initial_points(path)
    np.testing.assert_array_equal(positions, [[1,2,3],[4,5,6]])
    np.testing.assert_array_equal(colors, [[10,20,30],[40,50,60]])
