"""Photo-only package boundaries and projection-preserving depth initialization."""

from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from veriview3d.capture_input import load_capture
from veriview3d.capture_initialization import (initialize_capture_hull, normalized_capture_bounds,
                                              project_capture_points, unproject_capture_depth)


def capture_zip(path, leaked=False, corrupt=False, count=4):
    stream = BytesIO()
    Image.new("RGB", (64, 80), "orange").save(stream, format="PNG")
    photo = stream.getvalue()
    rows = [{"file": f"photo_{i}.png", "photo_sha256": hashlib.sha256(photo).hexdigest(),
             "width": 64, "height": 80, "box_normalized": [0.1, 0.2, 0.9, 0.8],
             "box_xyxy": [6.3, 15.8, 56.7, 63.2]} for i in range(1, count + 1)]
    manifest = {"schema": "veriview3d.capture_foreground.v1", "prompt_mode": "box", "photos": rows,
                "reference_masks_packaged": False, "cameras_packaged": False, "heldout_images_packaged": False}
    if leaked:
        rows[0]["camera"] = np.eye(4).tolist()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("capture_manifest.json", json.dumps(manifest))
        for index in range(1, count + 1):
            archive.writestr(f"photo_{index}.png", b"changed" if corrupt and index == 1 else photo)


@pytest.mark.parametrize('count', [4, 5])
def test_capture_loader_accepts_only_frozen_photo_box_contract(tmp_path, count):
    package = tmp_path / "input.zip"
    capture_zip(package, count=count)
    manifest, images = load_capture(package)
    assert len(manifest["photos"]) == len(images) == count
    assert images[0].shape == (80, 64, 3)
    capture_zip(package, leaked=True)
    with pytest.raises(ValueError, match="metadata"):
        load_capture(package)
    capture_zip(package, corrupt=True)
    with pytest.raises(ValueError, match="checksum"):
        load_capture(package)


@pytest.mark.parametrize('angle', [0, 0.8, -1.4])
def test_depth_unprojection_and_normalization_preserve_camera_pixels(angle):
    y, x = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    depth = (2 + 0.01 * x + 0.04 * y)[None]
    views = np.array([[[1., 0., 0., 0.3], [0., 1., 0., -0.2], [0., 0., 1., 0.4]]])
    c, s = np.cos(angle), np.sin(angle)
    views[0, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    k = np.array([[[14., 0., 6.], [0., 13., 6.], [0., 0., 1.]]])
    points = unproject_capture_depth(depth, views, k)
    px, py, valid = project_capture_points(points.reshape(-1, 3), views[0], k[0], 12)
    np.testing.assert_array_equal(px, x.ravel())
    np.testing.assert_array_equal(py, y.ravel())
    assert valid.all()
    lower, upper, normalized, report = normalized_capture_bounds(points, depth, np.ones_like(depth),
                                                                 np.ones_like(depth, dtype=bool), views)
    assert np.all(lower < upper)
    transformed = (points.reshape(-1, 3) - report["raw_center"]) / report["raw_radius"]
    nx, ny, nvalid = project_capture_points(transformed, normalized[0], k[0], 12)
    np.testing.assert_array_equal(nx, px)
    np.testing.assert_array_equal(ny, py)
    np.testing.assert_array_equal(nvalid, valid)


def test_empty_hull_is_failure_and_valid_sampling_is_repeatable():
    views = np.array([np.eye(4)])
    views[0, 2, 3] = 3
    k = np.array([[[8., 0., 8.], [0., 8., 8.], [0., 0., 1.]]])
    images = np.full((1, 16, 16, 3), [255, 70, 10], dtype=np.uint8)
    masks = np.zeros((1, 16, 16), dtype=bool)
    with pytest.raises(ValueError, match="Insufficient silhouette"):
        initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    masks[:] = True
    a = initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    b = initialize_capture_hull(np.full(3, -0.5), np.full(3, 0.5), views, k, masks, images, resolution=10, count=100)
    assert a[2] == b[2] == 1000
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_generated_gpu_runner_matches_tested_sources():
    from pathlib import Path
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('capture_builder', root / 'scripts/build_capture_reconstruction_runner.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build() == (root / 'kaggle/capture_reconstruction/run.py').read_text(encoding='utf-8')


def test_splat_export_encodes_scales_opacity_and_normalized_wxyz(tmp_path):
    torch = pytest.importorskip('torch')
    from veriview3d.capture_reconstruction import export_capture_splat
    saved = {'means': torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
             'quats': torch.tensor([[2., 0., 0., 0.], [0., 2., 0., 0.]]),
             'log_scales': torch.log(torch.tensor([[.1, .2, .3], [.4, .5, .6]])),
             'opacity_logits': torch.logit(torch.tensor([.25, .75])),
             'color_logits': torch.logit(torch.tensor([[.2, .4, .6], [.8, .6, .4]]))}
    path = tmp_path / 'test.splat'
    export_capture_splat(saved, path)
    dtype = np.dtype([('xyz', '<f4', (3,)), ('scale', '<f4', (3,)), ('rgba', 'u1', (4,)), ('quat', 'u1', (4,))])
    data = np.fromfile(path, dtype=dtype)
    assert path.stat().st_size == 64
    np.testing.assert_array_equal(data['xyz'], [[4, 5, 6], [1, 2, 3]])
    np.testing.assert_allclose(data['scale'][0], [.4, .5, .6], rtol=1e-6)
    np.testing.assert_array_equal(data['rgba'][:, 3], [191, 64])
    np.testing.assert_array_equal(data['quat'], [[128, 255, 128, 128], [255, 128, 128, 128]])

def test_frozen_capture_protocol_rejects_different_valid_photos(tmp_path):
    from veriview3d.capture_reconstruction import run_capture_reconstruction
    capture = tmp_path / 'input.zip'
    capture_zip(capture, count=5)
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='frozen protocol'):
        run_capture_reconstruction(capture, output, {'input_manifest_sha256': '0' * 64})
    report = json.loads((output / 'capture_reconstruction_report.json').read_text(encoding='utf-8'))
    assert report['status'] == 'failed'
    assert report['stage'] == 'input'
    assert not (output / 'checkpoint.pt').exists()
