"""Checkerboard calibration for a controlled phone-photo capture pilot."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def scale_intrinsics(
    matrix: np.ndarray,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Scale K for a pure resize; refuse crops or aspect-ratio changes."""
    source_width, source_height = source_size
    target_width, target_height = target_size
    if min(*source_size, *target_size) <= 0:
        raise ValueError("Image dimensions must be positive")
    sx = target_width / source_width
    sy = target_height / source_height
    if not np.isclose(sx, sy, rtol=1e-5):
        raise ValueError("Aspect ratio changed; apply crop/pad transform before using this matrix")
    k = np.asarray(matrix, dtype=np.float64).copy()
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("Intrinsics must be a finite 3x3 matrix")
    k[0, :] *= sx
    k[1, :] *= sy
    return k


def _board_points(columns: int, rows: int, square_size_mm: float) -> np.ndarray:
    if columns < 3 or rows < 3 or square_size_mm <= 0:
        raise ValueError("Use at least a 3x3 inner-corner board and a positive square size")
    grid = np.zeros((columns * rows, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_mm
    return grid


def calibrate_checkerboard(
    image_paths: list[Path],
    *,
    columns: int,
    rows: int,
    square_size_mm: float,
    min_views: int = 8,
) -> dict:
    """Estimate intrinsics and lens distortion from varied checkerboard photos.

    `columns` and `rows` count *inner corners*, not black/white squares.
    The images must come from the same camera, focal setting and resolution.
    """
    object_template = _board_points(columns, rows, square_size_mm)
    if min_views < 3:
        raise ValueError("min_views must be at least 3")
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    used: list[str] = []
    rejected: list[dict] = []
    image_size = None

    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            rejected.append({"image": path.name, "reason": "unreadable image"})
            continue
        current_size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            rejected.append({"image": path.name, "reason": "resolution mismatch"})
            continue
        found, corners = cv2.findChessboardCornersSB(image, (columns, rows))
        if not found:
            rejected.append({"image": path.name, "reason": "checkerboard corners not found"})
            continue
        object_points.append(object_template.copy())
        image_points.append(corners.astype(np.float32))
        used.append(path.name)

    if len(used) < min_views:
        raise ValueError(
            f"Only {len(used)} usable checkerboard photos; at least {min_views} varied views required. "
            f"Rejected: {rejected}"
        )
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    if not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise RuntimeError("Calibration returned invalid camera intrinsics")
    per_view = []
    for path, xyz, observed, rotation, translation in zip(
        used, object_points, image_points, rotations, translations
    ):
        predicted, _ = cv2.projectPoints(xyz, rotation, translation, matrix, distortion)
        error = float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=2))))
        per_view.append({"image": path, "reprojection_rms_px": round(error, 4)})
    return {
        "image_size_wh": list(image_size),
        "board_inner_corners": [columns, rows],
        "square_size_mm": square_size_mm,
        "camera_matrix": matrix.tolist(),
        "distortion_coefficients": distortion.ravel().tolist(),
        "overall_reprojection_rms_px": round(float(rms), 4),
        "used_images": used,
        "rejected_images": rejected,
        "per_view": per_view,
        "caution": "Use the same camera, zoom, focus mode, resolution and image orientation for capture; validate on held-out board photos",
    }


def undistort_with_calibration(image: np.ndarray, report: dict) -> tuple[np.ndarray, np.ndarray]:
    """Undistort without cropping and return the matching effective K matrix."""
    if image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or color image")
    current_size = (image.shape[1], image.shape[0])
    source_size = tuple(report["image_size_wh"])
    matrix = scale_intrinsics(np.asarray(report["camera_matrix"]), source_size, current_size)
    distortion = np.asarray(report["distortion_coefficients"], dtype=np.float64)
    if not np.isfinite(distortion).all():
        raise ValueError("Distortion coefficients must be finite")
    corrected = cv2.undistort(image, matrix, distortion, None, matrix)
    return corrected, matrix
