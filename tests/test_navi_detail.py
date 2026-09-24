"""Check that the texture diagnostic distinguishes aligned detail from blur."""

import numpy as np
import cv2

from scripts.measure_navi_detail import interior_detail


def test_aligned_texture_and_blur():
    rng = np.random.default_rng(7)
    image = np.zeros((512, 512, 4), dtype=np.uint8)
    image[80:430, 80:430, :3] = rng.integers(50, 205, size=(350, 350, 3), dtype=np.uint8)
    image[80:430, 80:430, 3] = 255
    exact = interior_detail(image, image)
    assert abs(exact["edge_contrast_ratio"] - 1) < 1e-3
    assert abs(exact["edge_alignment_correlation"] - 1) < 1e-3
    blurred = image.copy()
    blurred[:, :, :3] = cv2.GaussianBlur(image[:, :, :3], (11, 11), 2)
    softened = interior_detail(image, blurred)
    assert softened["edge_contrast_ratio"] < 0.1
    assert softened["edge_alignment_correlation"] < exact["edge_alignment_correlation"]
