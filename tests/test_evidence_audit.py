"""Guard against an audit silently accepting wrong scores or leaked splits."""
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

SPEC = importlib.util.spec_from_file_location('audit_evidence', Path(__file__).resolve().parents[1] / 'scripts/audit_evidence.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_audit_detects_metric_corruption_and_input_overlap() -> None:
    with pytest.raises(ValueError, match='!='):
        audit.close(0.5, 0.7, 'corrupted IoU')
    with pytest.raises(ValueError, match='Nonfinite'):
        audit.close(float('nan'), 0.7, 'missing result')
    with pytest.raises(ValueError, match='overlap'):
        audit.Audit().split([1, 2, 3, 4], [4, 5, 6, 7, 8, 9, 10, 11], 'leaked split')


def test_independent_audit_composites_premultiplied_render_once(tmp_path: Path) -> None:
    reference = tmp_path / 'reference.png'
    prediction = tmp_path / 'prediction.png'
    Image.fromarray(np.full((12, 12, 4), [255, 0, 0, 128], dtype=np.uint8)).save(reference)
    Image.fromarray(np.full((12, 12, 4), [120, 0, 0, 128], dtype=np.uint8)).save(prediction)
    metrics = audit.independent_pixel_metrics(reference, prediction)
    expected_mse = (8 / 255) ** 2 / 3
    assert metrics['psnr_db'] == pytest.approx(-10 * np.log10(expected_mse))
    assert metrics['silhouette_iou'] == 1
