from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from veriview3d.evaluation import compare_images, compare_premultiplied_rgba, evaluate_directory, json_safe_metrics  # noqa: E402


def _save(path: Path, rgba: np.ndarray) -> None:
    assert cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


def test_identical_rgba_images_score_perfectly(tmp_path: Path) -> None:
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[8:24, 8:24] = [255, 0, 0, 255]
    reference = tmp_path / "reference.png"
    prediction = tmp_path / "prediction.png"
    _save(reference, rgba)
    _save(prediction, rgba)

    result = compare_images(reference, prediction)

    assert result["psnr_db"] == float("inf")
    assert result["foreground_psnr_db"] == float("inf")
    assert result["ssim"] == pytest.approx(1.0)
    assert result["silhouette_iou"] == 1.0


def test_missing_prediction_is_reported(tmp_path: Path) -> None:
    reference_dir = tmp_path / "references"
    reference_dir.mkdir()
    _save(reference_dir / "view.png", np.zeros((16, 16, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="Missing predicted images"):
        evaluate_directory(reference_dir, tmp_path / "missing")


def test_premultiplied_gaussian_rgb_is_composited_once(tmp_path: Path) -> None:
    reference = np.zeros((32, 32, 4), dtype=np.uint8)
    reference[8:24, 8:24] = [255, 0, 0, 128]
    rendered = np.zeros_like(reference)
    rendered[8:24, 8:24] = [128, 0, 0, 128]
    reference_path = tmp_path / "reference.png"
    rendered_path = tmp_path / "rendered.png"
    _save(reference_path, reference)
    _save(rendered_path, rendered)

    correct = compare_premultiplied_rgba(reference_path, rendered_path)
    double_alpha = compare_images(reference_path, rendered_path)

    assert correct["psnr_db"] == float("inf")
    assert correct["ssim"] == pytest.approx(1.0)
    assert correct["silhouette_iou"] == 1.0
    assert double_alpha["psnr_db"] < 30
    with pytest.raises(ValueError, match="not premultiplied"):
        compare_premultiplied_rgba(reference_path, reference_path)


def test_perfect_score_is_strict_json_serializable(tmp_path: Path) -> None:
    import json

    rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
    reference = tmp_path / "same.png"
    _save(reference, rgba)
    payload = json_safe_metrics(compare_images(reference, reference))
    assert json.loads(json.dumps(payload, allow_nan=False))["psnr_db"] == "Infinity"
