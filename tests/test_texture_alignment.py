import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.texture_flow import align_texture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_texture_trial import edge_scores


def observations():
    rng = np.random.default_rng(8)
    render = cv2.GaussianBlur(rng.random((128, 128, 3), dtype=np.float32), (5, 5), 1.25)
    photo = np.roll(render, 2, axis=1)
    mask = np.ones((128, 128), bool)
    mask[:12] = False
    alpha = np.ones(mask.shape, dtype=np.float32)
    alpha[:, 40:50] = 0.2
    return render, photo, mask, alpha


def test_registration_direction_and_visibility():
    render, photo, mask, alpha = observations()
    aligned, shift = align_texture(render, photo, mask, alpha)
    assert shift.max() <= 4.001
    assert np.mean(abs(render - aligned)) < 0.65 * np.mean(abs(render - photo))
    unsafe = (~mask) | (alpha < 0.95)
    assert not shift[unsafe].any()
    assert np.array_equal(photo[unsafe], aligned[unsafe])


def test_identity_and_missing_support():
    render, photo, mask, alpha = observations()
    for image, valid in [(render, mask), (photo, np.zeros_like(mask))]:
        aligned, shift = align_texture(render, image, valid, alpha)
        assert not shift.any()
        assert np.array_equal(image, aligned)


def test_invalid_registration_inputs():
    render, photo, mask, alpha = observations()
    with pytest.raises(ValueError):
        align_texture(render, photo[:32], mask, alpha)
    with pytest.raises(ValueError):
        align_texture(render, photo, mask, alpha, limit=12.0)
    photo[2, 3, 0] = np.nan
    with pytest.raises(ValueError):
        align_texture(render, photo, mask, alpha)


def test_edge_metric_penalizes_shift_and_false_detail():
    ref = np.zeros((100, 100, 4), dtype=np.uint8)
    ref[:, :, 3] = 255
    ref[:, 30:45, :3] = 230
    assert edge_scores(ref, ref)["edge_f1"] == 1.0
    assert edge_scores(ref, np.roll(ref, 6, axis=1))["edge_f1"] == 0.0
    extra = ref.copy()
    extra[:, 70:80, :3] = 230
    scores = edge_scores(ref, extra)
    assert scores["edge_recall"] == 1.0
    assert scores["edge_precision"] < 0.6
    assert edge_scores(ref, np.zeros_like(ref))["edge_f1"] == 0.0


def test_frozen_texture_comparison():
    directory = Path(__file__).resolve().parents[1] / "evidence"
    reports = [
        json.loads((directory / (group + "_trial.json")).read_text())
        for group in ("texture", "texture_high", "texture_guided")
    ]
    runs = 0
    for case in ("box", "flower", "rhino"):
        base = reports[0][case]
        split = base["split"]
        assert set(split["inputs"]).isdisjoint(split["reserved"])
        expected = {f"r_{idx:03}.png" for idx in split["reserved"]}
        assert len(expected) == 8
        modes = set()
        for report in reports:
            data = report[case]
            assert data["points"] == base["points"] and data["split"] == split
            assert len(data["alignment"]) == len(split["inputs"])
            for name, metrics in data["metrics"].items():
                assert name not in modes
                modes.add(name)
                rows = metrics["per_view"]
                assert {row["image"] for row in rows} == expected
                for row in rows:
                    assert 0 <= row["edge_f1"] <= 1
                    assert row["alpha_rounding_pixels"] <= 4
                for key, mean in metrics["mean"].items():
                    assert np.mean([row[key] for row in rows]) == pytest.approx(mean, abs=1e-5)
                runs += len(rows)
        assert len(modes) == 10
    assert runs == 240
