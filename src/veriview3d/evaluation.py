"""Held-out image metrics for rendered 3D reconstructions."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def _load_rgba(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)


def _composite_white(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3].astype(np.float64) / 255.0
    alpha = rgba[:, :, 3:4].astype(np.float64) / 255.0
    return rgb * alpha + (1.0 - alpha)


def _ssim(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Mean RGB SSIM with an 11x11 Gaussian window on images in [0, 1]."""
    kernel = (11, 11)
    sigma = 1.5
    mu_x = cv2.GaussianBlur(reference, kernel, sigma)
    mu_y = cv2.GaussianBlur(prediction, kernel, sigma)
    sigma_x = cv2.GaussianBlur(reference * reference, kernel, sigma) - mu_x * mu_x
    sigma_y = cv2.GaussianBlur(prediction * prediction, kernel, sigma) - mu_y * mu_y
    sigma_xy = cv2.GaussianBlur(reference * prediction, kernel, sigma) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def compare_images(reference_path: Path, prediction_path: Path) -> dict:
    reference_rgba = _load_rgba(reference_path)
    prediction_rgba = _load_rgba(prediction_path)
    if reference_rgba.shape != prediction_rgba.shape:
        raise ValueError(f"Image size mismatch: {reference_path.name}")

    reference = _composite_white(reference_rgba)
    prediction = _composite_white(prediction_rgba)
    squared_error = (reference - prediction) ** 2
    mse = float(np.mean(squared_error))
    psnr = math.inf if mse == 0 else -10 * math.log10(mse)
    foreground = reference_rgba[:, :, 3] > 127
    foreground_mse = float(np.mean(squared_error[foreground])) if foreground.any() else math.nan
    foreground_psnr = math.inf if foreground_mse == 0 else -10 * math.log10(foreground_mse)

    # An RGB prediction has no meaningful silhouette mask. Report IoU only if
    # the prediction file has a genuine alpha channel (detected below).
    raw_prediction = cv2.imdecode(np.fromfile(str(prediction_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    has_alpha = raw_prediction.ndim == 3 and raw_prediction.shape[2] == 4
    silhouette_iou = None
    if has_alpha:
        predicted_foreground = prediction_rgba[:, :, 3] > 127
        union = np.logical_or(foreground, predicted_foreground).sum()
        silhouette_iou = (
            float(np.logical_and(foreground, predicted_foreground).sum() / union)
            if union
            else 1.0
        )

    return {
        "image": reference_path.name,
        "psnr_db": round(psnr, 4),
        "foreground_psnr_db": round(foreground_psnr, 4),
        "ssim": round(_ssim(reference, prediction), 5),
        "silhouette_iou": None if silhouette_iou is None else round(silhouette_iou, 5),
    }


def compare_premultiplied_rgba(reference_path: Path, prediction_path: Path) -> dict:
    """Score a gsplat RGBA PNG whose RGB channels are already alpha-weighted.

    gsplat returns RGB accumulated over Gaussians on black. Its white-background
    composite is RGB + (1 - alpha), while regular straight-alpha PNGs require
    RGB * alpha + (1 - alpha). The distinction matters most at object edges.
    """
    reference_rgba = _load_rgba(reference_path)
    prediction_rgba = _load_rgba(prediction_path)
    if reference_rgba.shape != prediction_rgba.shape:
        raise ValueError(f"Image size mismatch: {reference_path.name}")
    if np.any(prediction_rgba[:, :, :3].astype(np.int16) > prediction_rgba[:, :, 3:4].astype(np.int16) + 2):
        raise ValueError(f"Prediction RGB is not premultiplied by alpha: {prediction_path.name}")
    reference = _composite_white(reference_rgba)
    prediction_rgb = prediction_rgba[:, :, :3].astype(np.float64) / 255.0
    prediction_alpha = prediction_rgba[:, :, 3:4].astype(np.float64) / 255.0
    prediction = np.clip(prediction_rgb + (1.0 - prediction_alpha), 0.0, 1.0)
    squared_error = (reference - prediction) ** 2
    mse = float(np.mean(squared_error))
    psnr = math.inf if mse == 0 else -10 * math.log10(mse)
    foreground = reference_rgba[:, :, 3] > 127
    foreground_mse = float(np.mean(squared_error[foreground])) if foreground.any() else math.nan
    foreground_psnr = math.inf if foreground_mse == 0 else -10 * math.log10(foreground_mse)
    predicted_foreground = prediction_rgba[:, :, 3] > 127
    union = np.logical_or(foreground, predicted_foreground).sum()
    silhouette_iou = float(np.logical_and(foreground, predicted_foreground).sum() / union) if union else 1.0
    return {
        "image": reference_path.name,
        "psnr_db": round(psnr, 4),
        "foreground_psnr_db": round(foreground_psnr, 4),
        "ssim": round(_ssim(reference, prediction), 5),
        "silhouette_iou": round(silhouette_iou, 5),
    }


def evaluate_directory(reference_dir: Path, prediction_dir: Path) -> dict:
    references = sorted(reference_dir.glob("*.png"))
    if not references:
        raise ValueError(f"No PNG reference images in {reference_dir}")
    missing = [path.name for path in references if not (prediction_dir / path.name).exists()]
    if missing:
        raise ValueError(f"Missing predicted images: {', '.join(missing)}")
    cases = [compare_images(path, prediction_dir / path.name) for path in references]
    finite = lambda key: [case[key] for case in cases if case[key] is not None and np.isfinite(case[key])]
    summary = {key: round(float(np.mean(finite(key))), 5) if finite(key) else None for key in
               ("psnr_db", "foreground_psnr_db", "ssim", "silhouette_iou")}
    return {"view_count": len(cases), "per_view": cases, "mean": summary}


def evaluate_premultiplied_directory(reference_dir: Path, prediction_dir: Path) -> dict:
    """Evaluate gsplat PNGs whose stored RGB is already alpha-weighted."""
    references = sorted(reference_dir.glob("*.png"))
    if not references:
        raise ValueError(f"No PNG reference images in {reference_dir}")
    missing = [path.name for path in references if not (prediction_dir / path.name).exists()]
    if missing:
        raise ValueError(f"Missing predicted images: {', '.join(missing)}")
    cases = [compare_premultiplied_rgba(path, prediction_dir / path.name) for path in references]
    finite = lambda key: [case[key] for case in cases if case[key] is not None and np.isfinite(case[key])]
    summary = {key: round(float(np.mean(finite(key))), 5) if finite(key) else None for key in
               ("psnr_db", "foreground_psnr_db", "ssim", "silhouette_iou")}
    return {"view_count": len(cases), "per_view": cases, "mean": summary}


def json_safe_metrics(value):
    """Make metric reports strict JSON without hiding perfect or absent scores."""
    if isinstance(value, dict):
        return {key: json_safe_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe_metrics(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value
