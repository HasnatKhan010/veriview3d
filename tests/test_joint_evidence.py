"""Protect the paired comparisons without requiring a GPU or private input files."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    "trials, expected",
    [
        (("joint", "bounded", "staged"), 11),
        (("centers", "carving", "trim", "clearance", "initial_gaps"), 14),
        (("rotation", "anchor", "affinity", "hybrid", "stability"), 16),
    ],
)
def test_joint_results_share_the_same_views(trials, expected):
    folder = Path(__file__).resolve().parents[1] / "evidence"
    baseline = json.loads((folder / "texture_guided_trial.json").read_text())
    reports = [
        json.loads((folder / (name + "_trial.json")).read_text())
        for name in trials
    ]
    seen = set()
    count = 0
    for report in reports:
        for label, config in report["variants"].items():
            assert label not in seen
            seen.add(label)
            for case, split in report["split"].items():
                assert split == baseline[case]["split"]
                assert not set(split["inputs"]).intersection(split["reserved"])
                entry = report[case][label]
                assert entry["source"] == baseline[case]["source"]
                if "joint" not in trials:
                    for key in ("pairwise_deg", "fixed_frame_deg", "mean_angle_deg"):
                        assert 0 <= entry["camera"][key] <= 180
                measured = entry["metrics"]
                rows = measured["per_view"]
                assert len(rows) == 8
                assert {row["image"] for row in rows} == {
                    f"r_{i:03}.png" for i in split["reserved"]
                }
                if "centers" in trials:
                    assert max(entry["center_shift"]) < 1e-5
                    assert max(entry["orbit"]["rotation_deg"]) <= np.degrees(config["orbit"]) + 1e-5
                    for row in rows:
                        assert 0 <= row["filled_gap_pixels"] <= row["gap_pixels"]
                        assert row["filled_gap_pixels"] <= row["false_positive_pixels"]
                        assert 0 <= row["missing_pixels"] <= row["foreground_pixels"]
                count += len(rows)
                for key, mean in measured["mean"].items():
                    assert np.mean([row[key] for row in rows]) == pytest.approx(mean, abs=1e-5)
                if config is None:
                    assert label in ("guided", "original_guided")
                    for key in ("silhouette_iou", "foreground_psnr_db"):
                        assert measured["mean"][key] == pytest.approx(
                            baseline[case]["metrics"]["guided"]["mean"][key], abs=0.001
                        )
                    continue
                assert entry["max_motion"] <= config.get("limit", 0.04) + 1e-6
                assert len(entry["rotation_deg"]) == len(split["inputs"])
                assert max(entry["rotation_deg"]) <= np.degrees(config.get("rotation_limit", 0.055)) + 1e-6
                assert max(entry["translation"]) <= 0.028001
                if config.get("mode") == "camera":
                    assert entry["max_motion"] == 0
                if config.get("mode") == "shape":
                    assert max(entry["rotation_deg"]) == max(entry["translation"]) == 0
    assert count == 24 * expected and len(seen) == expected
