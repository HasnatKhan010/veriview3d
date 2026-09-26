import numpy as np
import pytest

from veriview3d.depth_initialization import sample_foreground_depth, DepthSamplingError


def inputs():
    depth = np.full((2, 12, 12, 1), 2., dtype=np.float32)
    confidence = np.ones((2, 12, 12), dtype=np.float32)
    raw = np.repeat(np.eye(4)[None, :3], 2, axis=0)
    views = np.repeat(np.eye(4)[None], 2, axis=0)
    k = np.repeat(np.array([[[10., 0., 6.], [0., 10., 6.], [0., 0., 1.]]]), 2, axis=0)
    masks = np.ones((2, 12, 12), dtype=bool)
    rgb = np.zeros((2, 12, 12, 3), dtype=np.uint8)
    rgb[0, :, :, 0] = 255
    rgb[1, :, :, 2] = 255
    normalization = {'raw_center': [0., 0., 0.], 'raw_radius': 1., 'raw_lower': [-3., -3., 1.],
                     'raw_upper': [3., 3., 3.], 'depth_confidence_median_cutoff': 1.}
    return [depth, confidence, raw, k, views, k.copy(), masks, rgb, normalization]


def test_balanced_source_colors_and_average_are_distinct_and_repeatable():
    a = sample_foreground_depth(*inputs(), count=20)
    b = sample_foreground_depth(*inputs(), count=20)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[1], np.tile([.5, .01, .5], (20, 1)))
    np.testing.assert_allclose(a[2][:10], np.tile([.99, .01, .01], (10, 1)))
    np.testing.assert_allclose(a[2][10:], np.tile([.01, .01, .99], (10, 1)))
    assert [row['selected_points'] for row in a[3]['rows']] == [10, 10]
    assert np.all(a[0][:, 2] == 2)


def test_empty_foreground_and_invalid_confidence_fail_instead_of_fallback():
    args = inputs()
    args[6][0] = False
    with pytest.raises(ValueError, match='eligible depth samples'):
        sample_foreground_depth(*args, count=20)
    args = inputs()
    args[1][0] = np.nan
    with pytest.raises(ValueError, match='eligible depth samples'):
        sample_foreground_depth(*args, count=20)


def test_unbalanced_budget_rejected():
    with pytest.raises(ValueError, match='divide evenly'):
        sample_foreground_depth(*inputs(), count=21)


def test_per_input_median_retains_low_scale_photo_without_v1_fallback():
    args = inputs()
    args[1][0] = 10
    args[1][1] = 1
    args[8]['depth_confidence_median_cutoff'] = 5.5
    with pytest.raises(DepthSamplingError) as caught:
        sample_foreground_depth(*args, count=20)
    assert [row['eligible_points'] for row in caught.value.diagnostic['rows']] == [144, 0]
    result = sample_foreground_depth(*args, count=20, confidence_rule='per_input_foreground_median')
    assert [row['effective_confidence_cutoff'] for row in result[3]['rows']] == [10, 1]
    assert [row['selected_points'] for row in result[3]['rows']] == [10, 10]


def test_depth_samples_and_colors_preserve_world_normalization_with_rotated_cameras():
    args = inputs()
    for index, angle in enumerate((.35, -.7)):
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        args[2][index, :3, :3] = rotation
        args[4][index, :3, :3] = rotation
    args[8]['raw_lower'], args[8]['raw_upper'] = [-5., -5., -5.], [5., 5., 5.]
    original = sample_foreground_depth(*args, count=20)
    center, radius = np.array([.2, -.3, .5]), 2.3
    args[8]['raw_center'], args[8]['raw_radius'] = center.tolist(), radius
    args[4][:, :3, 3] = np.einsum('nij,j->ni', args[2][:, :3, :3], center) / radius
    normalized = sample_foreground_depth(*args, count=20)
    np.testing.assert_allclose(normalized[0], (original[0] - center) / radius, atol=1e-7)
    np.testing.assert_array_equal(normalized[1], original[1])
    np.testing.assert_array_equal(normalized[2], original[2])
