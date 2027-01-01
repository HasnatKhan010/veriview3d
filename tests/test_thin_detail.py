"""CPU checks for the optional input-only thin detail experiments."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lifting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import support_lift

    return support_lift


def test_roundtrip_and_depth(lifting):
    k = np.array([[340, 0, 256], [0, 340, 256], [0, 0, 1]])
    view = np.array([[0, -1, 0, 0.3], [1, 0, 0, 0.1], [0, 0, 1, 2.5]])
    uv = np.array([[205, 182], [232, 318], [294, 187]])
    z = np.array([2.6, 2.9, 3.1])
    projected, depths = lifting.project(lifting.unproject(uv, z, view, k), view, k)
    np.testing.assert_allclose(projected, uv)
    np.testing.assert_allclose(depths, z)


def test_support_detection_and_solid_fallback(lifting):
    mask = np.zeros((256, 256), dtype=bool)
    mask[50:140, 35:221] = True
    for u in (50, 99, 148, 197):
        mask[135:208, u - 8:u + 8] = True
    parts = lifting.profiles(mask)
    assert len(parts) == 4
    assert np.all(np.diff([p[:, 1].mean() for p in parts]) > 0)
    mask[120:208, 35:221] = True
    records = np.zeros(10, dtype=[("xyz", "f4", 3)])
    inputs = {"masks": np.stack([mask] * 4), "prior": np.tile(np.eye(3), (4, 1, 1))}
    out, stats = lifting.lift(records, inputs, np.tile(np.eye(3, 4), (4, 1, 1)))
    assert stats["supports"] == 0
    assert np.array_equal(records, out)
    assert not np.shares_memory(out, records)


def test_residual_recovers_supported_stroke_without_changing_unseen_colors():
    torch = pytest.importorskip("torch")
    from experiments.stroke_fit import restore

    side = 32
    count = side**2
    indices = torch.arange(count)
    maps = [(indices, indices, torch.ones(count))]
    base = torch.full((count + 1, 3), 0.5)
    images = torch.full((1, side, side, 3), 0.5)
    images[0, 10:22, 16] = 0.25
    masks = torch.ones((1, side, side), dtype=torch.bool)
    out = restore(base, maps, images, masks, steps=5)
    assert out[15 * side + 16, 0] < 0.45
    assert torch.allclose(out[-1], base[-1])
    assert torch.equal(restore(base, maps, images, ~masks, steps=3), base)
    assert (out - base).abs().max() <= 0.181
    assert torch.all(base == 0.5)


def test_thin_trials_share_reserved_views_and_cameras():
    evidence = Path(__file__).resolve().parents[1] / "evidence"
    baseline = json.loads((evidence / "trim_trial.json").read_text())
    renders = 0
    for tag in ("strokes", "frequency", "limbs", "supports", "contact", "stance", "balance"):
        trial = json.loads((evidence / f"{tag}_trial.json").read_text())
        crops = json.loads((evidence / f"{tag}_crops.json").read_text())
        assert trial["split"] == baseline["split"]
        for case, split in trial["split"].items():
            assert set(split["reserved"]).isdisjoint(split["inputs"])
            expected = {f"r_{index:03}.png" for index in split["reserved"]}
            for name in trial["variants"]:
                row = trial[case][name]
                assert row["camera"] == baseline[case]["split_edge"]["camera"]
                views = row["metrics"]["per_view"]
                assert len(views) == len(expected) == 8
                assert {view["image"] for view in views} == expected
                renders += len(views)
                if case in crops["crops"]:
                    files = {f"r_{int(i):03}.png" for i in crops["crops"][case]}
                    assert set(crops[case][name]) == files
                    assert files <= expected
    assert renders == 528


def test_thin_region_rejects_empty_and_skips_solid_body(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from branch_fit import thin_region

    mask = np.zeros((256, 256), dtype=bool)
    with pytest.raises(ValueError):
        thin_region(mask)
    mask[40:180, 50:210] = True
    assert not thin_region(mask).any()
    mask[180:225, 80:91] = True
    found = thin_region(mask)
    assert found[210, 85]
    assert not found[95, 85]
    assert not (found & ~mask).any()


def test_gap_measurement_distinguishes_closing_a_gap_from_losing_a_leg():
    from scripts.score_thin_parts import legs

    ref = np.zeros((100, 100, 4), dtype=np.uint8)
    ref[20:80, 20:80, 3] = 255
    ref[45:80, 40:60, 3] = 0
    box = (0, 0, 100, 100)
    fused = ref.copy()
    fused[45:80, 40:60, 3] = 255
    assert legs(ref, fused, box)["blocked"] > 0
    missing = ref.copy()
    missing[45:80, 20:40, 3] = 0
    assert legs(ref, missing, box)["blocked"] == 0
    assert legs(ref, missing, box)["missing"] == 700
