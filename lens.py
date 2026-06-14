"""
lens.py
Radial lens distortion correction.

The model used is the standard OpenCV radial model:
    r_d = r_u * (1 + k1*r_u² + k2*r_u⁴)

k1 < 0  →  barrel distortion  (edges bow outward)
k1 > 0  →  pincushion         (edges bow inward)

For most phone / compact cameras, barrel distortion is the common case
and k1 in the range -0.05 .. -0.30 covers the vast majority of lenses.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_lens_correction(
    image: np.ndarray,
    k1: float,
    k2: float = 0.0,
) -> np.ndarray:
    """
    Undistort *image* using a simple radial model.

    The principal point is assumed to be the image centre and the focal
    length is estimated as max(width, height).  This is a reasonable
    approximation for consumer cameras when the exact calibration is unknown.
    """
    if k1 == 0.0 and k2 == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    f = float(max(w, h))
    K = np.array([[f, 0.0, cx],
                  [0.0, f,  cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    return cv2.undistort(image, K, D)


def estimate_k1(
    image: np.ndarray,
    marker_pts: np.ndarray,
) -> float:
    """
    Estimate the primary radial distortion coefficient k1 by measuring how
    much the four frame edges bow between the corner markers.

    Each edge should be a perfectly straight line.  Any deviation from
    straight is attributed to radial lens distortion.

    Parameters
    ----------
    image       : original (distorted) image
    marker_pts  : (4, 2) float32  ordered TL, TR, BR, BL

    Returns
    -------
    k1 estimate (typically negative for barrel distortion).
    Returns 0.0 if the edges cannot be detected reliably.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = w / 2.0, h / 2.0
    f = float(max(w, h))

    tl, tr, br, bl = marker_pts.astype(float)
    edges = [(tl, tr), (tr, br), (br, bl), (bl, tl)]

    k1_votes: List[float] = []

    for p0, p1 in edges:
        pts = _scan_edge(gray, p0, p1)
        if len(pts) < 6:
            continue

        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        elen = (dx ** 2 + dy ** 2) ** 0.5
        if elen < 80:
            continue

        ex, ey =  dx / elen,  dy / elen   # unit along edge
        nx, ny = -ey,         ex           # unit perpendicular

        # Perpendicular deviation of each detected point from the ideal line.
        t_vals, perp_devs = [], []
        for px, py in pts:
            t = (px - p0[0]) * ex + (py - p0[1]) * ey
            exp_x = p0[0] + t * ex
            exp_y = p0[1] + t * ey
            dev = (px - exp_x) * nx + (py - exp_y) * ny
            t_vals.append(t - elen / 2)   # centre at midpoint
            perp_devs.append(dev)

        ts   = np.array(t_vals)
        devs = np.array(perp_devs)
        if len(ts) < 4:
            continue

        coeffs = np.polyfit(ts, devs, 2)
        a = coeffs[0]   # quadratic coefficient

        # Perpendicular distance from image centre to the line p0-p1.
        d_perp = (
            (p1[0] - p0[0]) * (p0[1] - cy) - (p0[0] - cx) * (p1[1] - p0[1])
        ) / elen

        if abs(d_perp) < 30:
            continue   # edge passes too close to image centre; signal too weak

        L2 = (elen / 2) ** 2
        k1_est = a * (f ** 2) / (d_perp * L2)

        # Plausibility check – ignore wild estimates.
        if abs(k1_est) < 1.0:
            k1_votes.append(k1_est)

    if not k1_votes:
        return 0.0
    return float(np.median(k1_votes))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _scan_edge(
    gray: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    n_samples: int = 24,
    margin: int = 28,
) -> List[Tuple[float, float]]:
    """
    Walk from p0 to p1 in *n_samples* steps and at each step scan
    perpendicularly to locate the strongest gradient crossing (the frame edge).
    """
    h, w = gray.shape
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    elen = (dx ** 2 + dy ** 2) ** 0.5
    if elen == 0:
        return []
    nx, ny = -dy / elen, dx / elen   # perpendicular unit vector

    # Smooth slightly so single-pixel noise doesn't dominate.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    pts = []
    for i in range(1, n_samples):
        t  = i / n_samples
        ex = p0[0] + t * dx
        ey = p0[1] + t * dy

        best_grad = -1.0
        best_s    = 0
        for s in range(-margin, margin - 1):
            xi  = int(round(ex + s       * nx))
            yi  = int(round(ey + s       * ny))
            xi1 = int(round(ex + (s + 1) * nx))
            yi1 = int(round(ey + (s + 1) * ny))
            if not (0 <= xi < w and 0 <= yi < h
                    and 0 <= xi1 < w and 0 <= yi1 < h):
                continue
            g = abs(float(blurred[yi1, xi1]) - float(blurred[yi, xi]))
            if g > best_grad:
                best_grad = g
                best_s    = s

        if best_grad > 12.0:
            pts.append((ex + best_s * nx, ey + best_s * ny))

    return pts
