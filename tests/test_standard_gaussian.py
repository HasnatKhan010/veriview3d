import numpy as np
import pytest
from veriview3d.standard_gaussian import export_splats, validate_splats, SPLAT_DTYPE


def model():
    return {'means': np.array([[1, 2, 3]], np.float32),
            'scales': np.log(np.array([[.1, .2, .3]], np.float32)),
            'quats': np.array([[2, 0, 0, 0]], np.float32),
            'opacities': np.array([0], np.float32),
            'sh0': np.zeros((1, 1, 3), np.float32),
            'shN': np.arange(45, dtype=np.float32).reshape(1, 15, 3)}


def test_native_export_preserves_sh_and_parameter_conventions(tmp_path):
    values = model()
    report = export_splats(values, tmp_path)
    data = (tmp_path / 'model-sh3.ply').read_bytes()
    header, payload = data.split(b'end_header\n', 1)
    assert b'property float f_rest_44\n' in header
    row = np.frombuffer(payload, '<f4')
    np.testing.assert_array_equal(row[9:54], values['shN'].transpose(0, 2, 1).reshape(-1))
    np.testing.assert_allclose(row[55:58], values['scales'][0])
    np.testing.assert_array_equal(row[58:62], [1, 0, 0, 0])
    preview = np.fromfile(tmp_path / 'preview-dc.splat', dtype=SPLAT_DTYPE)
    np.testing.assert_array_equal(preview['xyz'][0], [1, 2, 3])
    np.testing.assert_allclose(preview['scale'][0], [.1, .2, .3])
    np.testing.assert_array_equal(preview['rgba'][0], [128, 128, 128, 128])
    assert report['native_sh_degree'] == 3


@pytest.mark.parametrize('field,value', [('quats', np.zeros((1, 4))),
    ('scales', np.full((1, 3), 1000)), ('means', np.full((1, 3), np.nan)),
    ('shN', np.zeros((1, 14, 3)))])
def test_reject_corrupt_exports(field, value):
    values = model()
    values[field] = value
    with pytest.raises(ValueError):
        validate_splats(values)
