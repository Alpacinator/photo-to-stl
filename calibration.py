"""
calibration.py
Computes and applies the perspective transform from detected marker positions
and known real-world hole-centre spacing.
"""

import cv2
import numpy as np
from typing import Tuple


def compute_transform(
    marker_pts: np.ndarray,
    spacing_w_mm: float,
    spacing_h_mm: float,
    scale_px_per_mm: float = 5.0,
    margin_mm: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[int, int]]:
    """
    Build a perspective transform that maps the 4 detected marker pixel
    positions to a flat, scaled, top-down view.

    Parameters
    ----------
    marker_pts      : (4, 2) float32 ordered TL, TR, BR, BL (pixel coords)
    spacing_w_mm    : horizontal hole-centre to hole-centre distance in mm
    spacing_h_mm    : vertical hole-centre to hole-centre distance in mm
    scale_px_per_mm : output resolution in pixels per mm
    margin_mm       : padding around the marker area in the output image

    Returns
    -------
    H           : 3x3 perspective transform matrix
    dst_pts     : destination (4, 2) float32 array (pixel coords in output)
    scale       : scale_px_per_mm (passed through for downstream use)
    out_size    : (width, height) of the output image in pixels
    """
    m = margin_mm * scale_px_per_mm
    W = spacing_w_mm * scale_px_per_mm
    H = spacing_h_mm * scale_px_per_mm

    dst = np.array(
        [[m, m], [m + W, m], [m + W, m + H], [m, m + H]],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(marker_pts, dst)
    out_size = (int(2 * m + W), int(2 * m + H))

    return transform, dst, scale_px_per_mm, out_size


def apply_transform(
    image: np.ndarray,
    H: np.ndarray,
    out_size: Tuple[int, int],
) -> np.ndarray:
    """Warp *image* with homography *H* to produce a corrected image."""
    return cv2.warpPerspective(image, H, out_size)
