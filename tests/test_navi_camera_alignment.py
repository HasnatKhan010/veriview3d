"""The diagnostic gauge transform must preserve every input projection."""

import numpy as np
from PIL import Image

from scripts.package_navi_third_appearance import aligned_camera, protocol_sha
from scripts.evaluate_navi_third_appearance import white_composite


def test_browser_display_composites_premultiplied_pixels_once(tmp_path):
    reference, prediction = tmp_path / "reference.png", tmp_path / "prediction.png"
    Image.fromarray(np.full((2, 2, 4), [255, 0, 0, 128], dtype=np.uint8)).save(reference)
    Image.fromarray(np.full((2, 2, 4), [128, 0, 0, 128], dtype=np.uint8)).save(prediction)
    np.testing.assert_array_equal(np.asarray(white_composite(reference, False)),
                                  np.asarray(white_composite(prediction, True)))
    np.testing.assert_array_equal(np.asarray(white_composite(prediction, True))[0, 0], [255, 127, 127])


def test_protocol_hash_survives_git_windows_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{\n  "seed": 42\n}\n')
    crlf.write_bytes(b'{\r\n  "seed": 42\r\n}\r\n')
    assert protocol_sha(lf) == protocol_sha(crlf)


def test_similarity_camera_transform_preserves_projection():
    angle = 0.63
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    alignment = (2.7, rotation, np.array([1.2, -0.3, 2.0]), np.array([-0.4, 2.5, 1.1]))
    view = np.eye(4)
    view[:3, 3] = [0.3, -0.8, 4.2]
    points = np.random.default_rng(9).normal(size=(30, 3))
    scale, rot, pm, tm = alignment
    transformed = scale * (points - pm) @ rot + tm
    aligned = aligned_camera(view, alignment)
    original_camera_points = points @ view[:3, :3].T + view[:3, 3]
    aligned_camera_points = transformed @ aligned[:3, :3].T + aligned[:3, 3]
    np.testing.assert_allclose(aligned_camera_points, scale * original_camera_points, atol=1e-12)
    np.testing.assert_allclose(aligned_camera_points[:, :2] / aligned_camera_points[:, 2:3],
                               original_camera_points[:, :2] / original_camera_points[:, 2:3], atol=1e-12)
