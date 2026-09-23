import numpy as np
import pytest

from veriview3d.view_guidance import recommend_next_view


def test_guidance_finds_novel_overlapping_angle_from_repeated_views() -> None:
    cameras = np.tile(np.array([[1.0, 0.0, 0.0]]), (4, 1))
    result = recommend_next_view(cameras, np.zeros(3))
    assert result["status"] == "ok"
    assert 20 <= result["nearest_existing_view_deg"] <= 70
    assert abs(result["turn_from_latest_deg"]) > 0


def test_guidance_rejects_camera_at_target() -> None:
    with pytest.raises(ValueError, match="coincides"):
        recommend_next_view(np.zeros((1, 3)), np.zeros(3))


def test_guidance_can_report_no_safe_candidate() -> None:
    # A dense orbit leaves no candidate with at least 90 degrees of novelty.
    angles = np.radians(np.arange(0, 360, 15))
    cameras = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    result = recommend_next_view(
        cameras, np.zeros(3), min_novelty_deg=90, max_overlap_gap_deg=100
    )
    assert result["status"] == "no_candidate"
