"""Evaluation-only camera coordinate conversion through a row-vector Sim(3)."""
import numpy as np


def camera_in_source_coordinates(view, scale, rotation, source_mean, target_mean):
    """Target-world camera for source points; x_target=s*(x_source-p)@Q+t."""
    view = np.asarray(view, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    source_mean, target_mean = [np.asarray(x, dtype=np.float64) for x in (source_mean, target_mean)]
    if (view.shape != (4, 4) or rotation.shape != (3, 3) or source_mean.shape != (3,) or target_mean.shape != (3,) or
            not np.isfinite(scale) or scale <= 0 or
            any(not np.isfinite(x).all() for x in (view, rotation, source_mean, target_mean)) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError('Invalid evaluation similarity or camera')
    target_center = -view[:3, :3].T @ view[:3, 3]
    source_center = (target_center - target_mean) @ rotation.T / scale + source_mean
    result = np.eye(4)
    result[:3, :3] = view[:3, :3] @ rotation.T
    result[:3, 3] = -result[:3, :3] @ source_center
    return result
