import numpy as np
import pytest

from veriview3d.focal_prior import long_edge_intrinsics


def test_letterbox_focal_prior():
    k = long_edge_intrinsics(4080, 3072, 24)
    assert k[0, 0] == pytest.approx(512 * 24 / 36)
    assert k[1, 1] == pytest.approx(4080 * 24 / 36 * 386 / 3072)
    np.testing.assert_array_equal(k[:, 2], [256, 256, 1])
    portrait = long_edge_intrinsics(3072, 4080, 24)
    np.testing.assert_allclose(k.diagonal()[:2], portrait.diagonal()[:2][::-1])


@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf])
def test_invalid_focal_prior(bad):
    with pytest.raises(ValueError):
        long_edge_intrinsics(4080, 3072, bad)
