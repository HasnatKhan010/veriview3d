import numpy as np
from veriview3d.hull_surface import boundary_voxels, visible_input_colors


def test_six_neighbor_boundary_has_no_interior_and_keeps_exposed_holes():
    grid = np.ones((5, 5, 5), dtype=bool)
    shell = boundary_voxels(grid)
    assert shell.sum() == 125 - 27
    assert not shell[2, 2, 2]
    grid[2, 2, 2] = False
    shell = boundary_voxels(grid)
    assert not shell[2, 2, 2]
    assert shell[2, 2, 1] and shell[2, 1, 2] and shell[1, 2, 2]


def test_front_depth_rejects_occluded_color_and_reports_fallback():
    points = np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., 1.5]])
    view = np.eye(4)
    k = np.array([[1., 0., 2.], [0., 1., 2.], [0., 0., 1.]])
    image = np.zeros((5, 5, 4), dtype=np.uint8)
    image[2, 2] = [255, 0, 0, 255]
    reverse = np.diag([-1., 1., -1., 1.])
    reverse[2, 3] = 3
    blue = image.copy()
    blue[2, 2] = [0, 0, 255, 255]
    colors, report = visible_input_colors(points, points, [(view, k), (reverse, k)], [image, blue], .1)
    np.testing.assert_allclose(colors, [[.99, .01, .01], [.01, .01, .99], [.5, .01, .5]])
    assert report['points_using_fallback_all_input_average'] == 1
    assert report['near_front_input_count_histogram'] == {'1': 2, '2': 0}
