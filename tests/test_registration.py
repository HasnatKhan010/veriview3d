import numpy as np
import pytest

from experiments.registration import register


def inputs():
    views = np.tile(np.eye(4)[:3], (4, 1, 1))
    ks = np.tile(np.array([[100,0,30],[0,100,30],[0,0,1.]]), (4, 1, 1))
    depths = np.ones((4, 60, 60))
    masks = np.ones_like(depths, bool)
    rgb = np.zeros((*depths.shape, 3), dtype=np.uint8)
    return views, ks, depths, masks, rgb


def test_depth_misalignment_and_unsupported_camera():
    views, ks, depths, masks, rgb = inputs()
    views[1,2,3] = .012
    masks[3] = False
    result, trace = register(views, ks, depths, masks, rgb)
    assert trace['pairs'][0] > 0
    assert abs(result[1,2,3]-result[0,2,3]) < .005
    np.testing.assert_array_equal(result[3], views[3])
    np.testing.assert_allclose(np.linalg.det(result[:, :, :3]), 1)


def test_disjoint_surfaces_keep_poses():
    views, ks, depths, masks, rgb = inputs()
    views[:,2,3] = np.arange(4)
    result, trace = register(views, ks, depths, masks, rgb)
    assert trace['pairs'] == [0]
    np.testing.assert_array_equal(views, result)
    with pytest.raises(ValueError):
        register(views, ks, depths, masks, rgb, strength=0)



def test_reject_corrupted_or_misaligned_data():
    views, ks, depths, masks, rgb = inputs()
    with pytest.raises(ValueError):
        register(views, ks, depths, masks[1:], rgb)
    depths[1, 10, 20] = np.nan
    with pytest.raises(ValueError):
        register(views, ks, depths, masks, rgb)
