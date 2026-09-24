"""Deterministic next-view proposal from estimated camera positions.

This is a geometric baseline. It needs a usable object center and camera poses;
its overlap angle is only a proxy for actual feature overlap or visibility.
"""

from __future__ import annotations

import math

import numpy as np


def _direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    return np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )


def _wrap_signed(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def recommend_next_view(
    camera_centers: np.ndarray,
    object_center: np.ndarray,
    *,
    min_novelty_deg: float = 20.0,
    max_overlap_gap_deg: float = 70.0,
    azimuth_step_deg: int = 15,
    elevations_deg: tuple[int, ...] = (-30, -15, 0, 15, 30),
    candidate_centers: np.ndarray | None = None,
) -> dict:
    """Select a candidate that is new but near at least one existing view.

    `camera_centers` is Nx3 in an arbitrary *z-up* world frame, with the final
    row representing the most recent camera. The suggested azimuth is relative
    to that frame. A phone UI must convert it to a user-facing direction.
    """
    cameras = np.asarray(camera_centers, dtype=np.float64)
    target = np.asarray(object_center, dtype=np.float64)
    if cameras.ndim != 2 or cameras.shape[1] != 3 or not len(cameras):
        raise ValueError("camera_centers must be a nonempty Nx3 array")
    if target.shape != (3,) or not np.isfinite(cameras).all() or not np.isfinite(target).all():
        raise ValueError("Camera centers and object center must be finite 3D points")
    if not (0 < min_novelty_deg < max_overlap_gap_deg < 180):
        raise ValueError("Require 0 < min novelty < max overlap gap < 180 degrees")
    if azimuth_step_deg < 1 or 360 % azimuth_step_deg:
        raise ValueError("azimuth_step_deg must divide 360")

    rays = cameras - target
    lengths = np.linalg.norm(rays, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("A camera center coincides with the object center")
    observed = rays / lengths[:, None]
    latest = observed[-1]
    latest_azimuth = math.degrees(math.atan2(latest[1], latest[0])) % 360
    latest_elevation = math.degrees(math.asin(np.clip(latest[2], -1, 1)))

    choices = []
    if candidate_centers is None:
        for elevation in elevations_deg:
            if not (-89 < elevation < 89):
                raise ValueError("Candidate elevations must lie between -89 and 89 degrees")
            for azimuth in range(0, 360, azimuth_step_deg):
                choices.append((None, float(azimuth), float(elevation), _direction(azimuth, elevation)))
    else:
        available = np.asarray(candidate_centers, dtype=np.float64)
        if available.ndim != 2 or available.shape[1] != 3 or not np.isfinite(available).all():
            raise ValueError("candidate_centers must be a finite Mx3 array")
        for index, center in enumerate(available):
            ray = center - target
            length = np.linalg.norm(ray)
            if length < 1e-8:
                raise ValueError("A candidate camera coincides with the object center")
            ray = ray / length
            azimuth = math.degrees(math.atan2(ray[1], ray[0])) % 360
            elevation = math.degrees(math.asin(np.clip(ray[2], -1, 1)))
            choices.append((index, azimuth, elevation, ray))

    best = None
    for index, azimuth, elevation, candidate in choices:
        angles = np.degrees(np.arccos(np.clip(observed @ candidate, -1.0, 1.0)))
        nearest = float(np.min(angles))
        if nearest < min_novelty_deg or nearest > max_overlap_gap_deg:
            continue
        relative_turn = _wrap_signed(azimuth - latest_azimuth)
        elevation_change = elevation - latest_elevation
        # Favor geometric novelty, then a practical, nearly level move.
        score = nearest - 0.12 * abs(elevation) - 0.015 * abs(relative_turn)
        choice = {
            "status": "ok",
            "azimuth_deg": float(azimuth),
            "elevation_deg": float(elevation),
            "turn_from_latest_deg": round(relative_turn, 1),
            "elevation_change_from_latest_deg": round(elevation_change, 1),
            "nearest_existing_view_deg": round(nearest, 1),
            "score": round(score, 3),
            "basis": "angular novelty with a nearest-view overlap constraint",
        }
        if index is not None:
            choice["candidate_index"] = index
        if best is None or score > best[0]:
            best = (score, choice)

    if best is None:
        return {
            "status": "no_candidate",
            "reason": "No candidate satisfies both novelty and estimated overlap constraints",
        }
    return best[1]
