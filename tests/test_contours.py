import numpy as np

from experiments.contours import register


def test_consistent_masks_do_not_move_camera():
    view = np.tile(np.eye(4)[:3], (4,1,1))
    k = np.tile(np.eye(3), (4,1,1))
    mask = np.zeros((4,24,24), dtype=bool)
    mask[:, 4:20, 4:20] = True
    depth = mask.astype(float)
    adjusted, info = register(view, k, depth, mask)
    assert not info['accepted']
    np.testing.assert_array_equal(view, adjusted)
    depth[1] = 0
    adjusted, info = register(view, k, depth, mask)
    assert not info['accepted']
    np.testing.assert_array_equal(view, adjusted)


def test_correct_shift_but_anchor_first_camera():
    view = np.tile(np.eye(4)[:3], (4,1,1))
    view[2,0,3] = .03
    k = np.tile(np.array([[400,0,12],[0,400,12],[0,0,1.]]), (4,1,1))
    mask = np.zeros((4,24,24), dtype=bool)
    mask[:, 4:20, 4:20] = True
    adjusted, info = register(view, k, mask.astype(float), mask)
    assert info['accepted']
    assert info['after'] < info['before']
    np.testing.assert_array_equal(view[0], adjusted[0])
    assert abs(adjusted[2,0,3]) < .03
