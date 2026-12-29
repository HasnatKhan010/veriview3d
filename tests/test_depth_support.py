import numpy as np
import pytest

from experiments.depth_support import carving_margin


def test_keep_slack_for_missing_depth_and_discontinuities():
    depth = np.ones((2, 25, 25), dtype=np.float32)
    depth[0, :, 14:] = 1.2
    measured = depth.copy()
    measured[1, 6, 6] = 0.
    masks = np.ones_like(depth, dtype=bool)
    masks[0, 5, 6] = False
    margin = carving_margin(depth, measured, masks)
    assert margin[1, 12, 12] == pytest.approx(.004)
    assert margin[0, 12, 12] == pytest.approx(.025)
    assert margin[1, 6, 6] == pytest.approx(.025)
    assert margin[0, 5, 6] == pytest.approx(.025)
    assert .004 < margin[1, 8, 6] < .025
    assert np.all((margin >= .004) & (margin <= .025))


def test_reject_invalid_depth():
    x = np.ones((1, 6, 6))
    with pytest.raises(ValueError):
        carving_margin(x, x[0], x)
    with pytest.raises(ValueError):
        carving_margin(x, x, x, inner=.06)
    with pytest.raises(ValueError):
        carving_margin(x * np.nan, x, x)
