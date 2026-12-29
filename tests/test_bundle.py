"""Synthetic camera checks independent of the NAVI captures or any GPU."""
import numpy as np
import pytest

from veriview3d.bundle import adjust, select_pairs


def scene():
    views = np.repeat(np.eye(4)[None, :3], 4, axis=0)
    views[:, 0, 3] = [0, -.12, .2, .4]
    k = np.repeat(np.array([[[300., 0., 256.], [0., 300., 256.], [0., 0., 1.]]]), 4, axis=0)
    x, y = np.meshgrid(np.arange(210., 311., 20), np.arange(200., 301., 20))
    xy = np.stack([x.flatten(), y.flatten()], axis=1)
    ids = np.tile([0, 1, 0], (len(xy), 1))
    rows = np.column_stack([ids, xy, xy - [36., 0.], np.ones(len(xy))])
    return views, k, np.ones((4, 512, 512)), rows


def test_bundle_improves_validation_without_moving_unmatched_cameras():
    views, k, depths, matches = scene()
    views[1, 0, 3] += .018
    pairs = select_pairs(matches, views, k, depths)
    fitted, anchors, info = adjust(views, k, pairs)
    assert info['accepted']
    assert info['median_after_px'] < 0.2 * info['median_before_px']
    assert len(anchors) == 2 * info['train']
    assert info['train'] + info['validation'] == len(matches)
    np.testing.assert_array_equal(fitted[2:], views[2:])
    np.testing.assert_allclose(np.linalg.det(fitted[:, :, :3]), 1, atol=1e-7)


def test_unsupported_or_inconsistent_pairs_are_rejected():
    v, k, d, rows = scene()
    assert not select_pairs(rows, v, k, d*0)
    bad = rows.copy()
    bad[:, 5] += 100
    assert not select_pairs(bad, v, k, d)
    repeated = np.repeat(rows[:1], 12, axis=0)
    assert not select_pairs(repeated, v, k, d)
    preserved, anchors, info = adjust(v, k, [])
    assert not info['accepted'] and not anchors.size
    np.testing.assert_array_equal(v, preserved)


def test_no_gain_preserves_existing_poses():
    v, k, d, rows = scene()
    fitted, _, info = adjust(v, k, select_pairs(rows, v, k, d))
    assert info['median_before_px'] == pytest.approx(0., abs=1e-8)
    np.testing.assert_allclose(fitted, v, atol=1e-8)
