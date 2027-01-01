"""Regression checks for the protected silhouette and dark stroke fits."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    import coverage_fit

    return coverage_fit


def test_gate_rejects_local_losses_even_when_totals_improve(coverage):
    before = [[20, 20, 8], [10, 10, 3]]
    assert coverage.improves(before, [[19, 18, 6], [10, 9, 4]])
    assert not coverage.improves(before, [[5, 5, 3], [11, 9, 2]])
    assert not coverage.improves(before, [[19, 18, 8], [10, 9, 3]])
    assert not coverage.improves(before, [[16, 25, 6], [10, 9, 4]])
    with pytest.raises(ValueError):
        coverage.improves(before, before[:1])


@pytest.mark.parametrize("accept", [True, False])
def test_protected_fit_changes_only_positions_and_can_roll_back(coverage, monkeypatch, accept):
    import branch_fit

    model = np.zeros(3, dtype=[("xyz", "f4", 3), ("color", "u1", 4)])
    model["color"] = 123
    before = model.copy()
    monkeypatch.setattr(
        branch_fit,
        "deform",
        lambda xyz, *args, **kw: (xyz + 0.01, {"max_motion": 0.018}),
    )
    rows = iter([[[7, 8, 5]], [[6 if accept else 8, 4, 2]]])
    monkeypatch.setattr(coverage, "counts", lambda *args: next(rows))
    fitted, report = coverage.protected_fit(model, {}, None)
    assert report["accepted"] is accept
    assert np.array_equal(before, model)
    assert np.array_equal(fitted["color"], before["color"])
    assert not np.shares_memory(model, fitted)
    np.testing.assert_allclose(fitted["xyz"], 0.01 if accept else 0)


def test_ridge_fit_preserves_unobserved_and_flat_colors():
    torch = pytest.importorskip("torch")
    from experiments.stroke_fit import restore

    side = 32
    count = side**2
    index = torch.arange(count)
    maps = [(index, index, torch.ones(count))]
    base = torch.full((count + 1, 3), 0.5)
    rgb = torch.full((1, side, side, 3), 0.5)
    masks = torch.ones((1, side, side), dtype=torch.bool)
    assert torch.equal(restore(base, maps, rgb, masks, ridge=2.5), base)
    rgb[0, 10:22, 16] = 0.3
    updated = restore(base, maps, rgb, masks, ridge=2.5)
    assert updated[15 * side + 16, 0] < 0.4
    assert torch.equal(updated[-1], base[-1])
    assert (updated - base).abs().max() <= 0.181
    assert torch.equal(restore(base, maps, rgb, ~masks, ridge=2.5), base)


def test_final_trial_pairs_cameras_and_keeps_all_samples(coverage):
    evidence = ROOT / "evidence"
    trial = json.loads((evidence / "finish_trial.json").read_text())
    previous = json.loads((evidence / "balance_trial.json").read_text())
    assert trial["split"] == previous["split"]
    for case, split in trial["split"].items():
        control = previous[case]["balanced_05"]
        expected = {f"r_{i:03}.png" for i in split["reserved"]}
        assert not set(split["inputs"]) & set(split["reserved"])
        for name in trial["variants"]:
            entry = trial[case][name]
            assert entry["camera"] == control["camera"]
            assert entry["points"] == control["points"]
            images = [v["image"] for v in entry["metrics"]["per_view"]]
            assert len(images) == len(expected) == 8
            assert set(images) == expected
            if entry.get("accepted"):
                assert coverage.improves(entry["before"], entry["proposed"])
    assert trial["rhino"]["protected_ridge"]["accepted"]
    assert not trial["flower"]["protected_ridge"]["accepted"]
    assert not trial["box"]["protected_ridge"]["accepted"]
