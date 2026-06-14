"""
detection.py
Detects the 4 corner markers (holes in the calibration frame) and the inner
boundary of the frame in a perspective-corrected image.
"""

import cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def diagnose_markers(image: np.ndarray) -> Dict[str, Any]:
    """
    Run marker detection and return a full diagnostic report.

    Mirrors the two-stage logic of detect_markers() so that the test dialog
    shows exactly what the live detector does.

    Report keys
    -----------
    approach         : 'frame_first' | 'quadrant_fallback' | None
    frame_quad       : (4, 2) float32 inner-boundary quad or None
    frame_quad_r     : search radius used per corner (pixels)
    blobs_normal / blobs_inverted : candidates at winning contrast level
    quadrant_results : per-corner result dict (found, blob, n_candidates …)
    pts              : final (4, 2) float32 or None
    polarity         : 'normal' | 'inverted' | None
    contrast_attempt : 0-based contrast step that succeeded
    success          : bool
    """
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w     = gray.shape
    img_area = float(h * w)

    report: Dict[str, Any] = {
        "approach":        None,
        "frame_quad":      None,
        "frame_quad_r":    0,
        "blobs_normal":    [],
        "blobs_inverted":  [],
        "quadrant_results": {},
        "pts":             None,
        "polarity":        None,
        "contrast_boost":  1.0,
        "contrast_attempt": 0,
        "success":         False,
        "img_w": w,
        "img_h": h,
    }

    min_side = max(30, min(w, h) * 0.10)

    # Collect all hole candidates (same routine as find_all_holes).
    blobs = _collect_all_blobs(gray, img_area)
    report["blobs_normal"] = blobs

    if len(blobs) < 4:
        for name in ("tl", "tr", "br", "bl"):
            report["quadrant_results"][name] = {
                "found": False, "blob": None,
                "n_candidates": len(blobs), "all_candidates": blobs,
            }
        return report

    pts = _select_corner_quad(blobs, min_side)

    if pts is not None:
        report["approach"] = "enclosing_quad"
        report["pts"]      = pts
        report["success"]  = True
        for i, name in enumerate(("tl", "tr", "br", "bl")):
            fp = pts[i]
            chosen = min(
                blobs,
                key=lambda b: (b["cx"] - fp[0]) ** 2 + (b["cy"] - fp[1]) ** 2,
                default=None,
            )
            report["quadrant_results"][name] = {
                "found": True,
                "blob":  chosen,
                "n_candidates": len(blobs),
                "all_candidates": blobs,
            }
        return report

    # No valid quad found.
    for name in ("tl", "tr", "br", "bl"):
        report["quadrant_results"][name] = {
            "found": False, "blob": None,
            "n_candidates": len(blobs), "all_candidates": blobs,
        }
    return report


def refine_marker_position(
    image: np.ndarray,
    click_pt: Tuple[float, float],
    search_radius: int = 80,
    max_snap_px: int = 40,
) -> Tuple[float, float]:
    """
    Given a manually clicked point, search a local region to find the actual
    marker (hole) centroid.  Tries multiple contrast levels and both polarities.

    The result is only accepted if the nearest blob centre is within
    *max_snap_px* of the click.  Otherwise the original click is returned
    unchanged.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = gray.shape
    cx, cy = int(round(click_pt[0])), int(round(click_pt[1]))

    x1 = max(0, cx - search_radius)
    y1 = max(0, cy - search_radius)
    x2 = min(iw, cx + search_radius)
    y2 = min(ih, cy + search_radius)

    region      = gray[y1:y2, x1:x2]
    region_area = float(region.shape[0] * region.shape[1])
    if region_area == 0:
        return click_pt

    best_pos:  Optional[Tuple[float, float]] = None
    best_dist  = float("inf")

    for attempt in range(10):
        alpha  = 1.0 + attempt * 0.1
        g_base = cv2.convertScaleAbs(region, alpha=alpha)

        for inverted in (False, True):
            g = (255 - g_base) if inverted else g_base
            _, binary = cv2.threshold(g, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            blobs = _extract_blobs(binary, region_area)

            rel_cx = float(cx - x1)
            rel_cy = float(cy - y1)
            for b in blobs:
                dist = ((b["cx"] - rel_cx) ** 2
                        + (b["cy"] - rel_cy) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_pos  = (b["cx"] + x1, b["cy"] + y1)

        if best_pos is not None:
            break

    # Only accept the snap if the blob is close enough to the click.
    if best_pos is not None and best_dist <= max_snap_px:
        return best_pos
    return click_pt


def build_diagnostic_image(image: np.ndarray, report: Dict[str, Any]) -> np.ndarray:
    """
    Draw a diagnostic overlay using the result of diagnose_markers().

    Frame-first mode  : draws the detected inner-boundary quad in cyan, plus
                        the per-corner search circles in grey.
    Quadrant fallback : draws the image-centre dividing lines as before.
    Either mode       : colour-coded markers or red-X per corner.
    """
    vis = image.copy()
    h, w = vis.shape[:2]

    QUAD_LINE  = (180, 180, 180)
    BLOB_ALL   = (0, 200, 200)
    LABEL_COL  = (255, 255, 255)
    RED        = (0, 0, 220)
    CYAN       = (230, 210, 0)
    MARKER_COL = [
        (0,   80, 255),
        (0,  200, 255),
        (0,  220,   0),
        (255, 80,   0),
    ]
    LABELS = ["TL", "TR", "BR", "BL"]

    approach   = report.get("approach")
    pts        = report.get("pts")

    if approach == "enclosing_quad":
        cv2.putText(vis, "enclosing-quad search", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, QUAD_LINE, 1)
        # Draw the chosen quadrilateral so its shape is visible.
        if pts is not None:
            quad_draw = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [quad_draw], True, CYAN, 2, cv2.LINE_AA)
    else:
        cv2.putText(vis, "no quad found", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, QUAD_LINE, 1)

    # All candidate holes (every blob considered).
    winning_blobs = report.get("blobs_normal", [])
    for b in winning_blobs:
        cx, cy = int(b["cx"]), int(b["cy"])
        r = max(4, int((b["area"] ** 0.5) / 2))
        cv2.circle(vis, (cx, cy), r, BLOB_ALL, 1, cv2.LINE_AA)

    # Per-corner: selected marker or red X.
    qr = report.get("quadrant_results", {})

    corner_positions = [
        (w // 4,     h // 4),
        (3*w // 4,   h // 4),
        (3*w // 4, 3*h // 4),
        (w // 4,   3*h // 4),
        ]

    for i, name in enumerate(("tl", "tr", "br", "bl")):
        q = qr.get(name, {})
        if q.get("found") and q.get("blob"):
            b = q["blob"]
            cx, cy = int(b["cx"]), int(b["cy"])
            col = MARKER_COL[i]
            cv2.circle(vis, (cx, cy), 12, col, -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 14, LABEL_COL, 2, cv2.LINE_AA)
            cv2.putText(vis, LABELS[i], (cx+17, cy+6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COL, 2)
        else:
            mx, my = corner_positions[i]
            cv2.line(vis, (mx-20, my-20), (mx+20, my+20), RED, 3)
            cv2.line(vis, (mx+20, my-20), (mx-20, my+20), RED, 3)
            cv2.putText(vis, f"{LABELS[i]}: not found", (mx-50, my+40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)

    return vis


def _collect_all_blobs(
    gray: np.ndarray,
    img_area: float,
    dedup_px: float = 8.0,
) -> List[Dict]:
    """
    Collect every circular blob across both polarities and 10 contrast levels.

    When the same physical hole is detected more than once (at slightly
    different positions across contrast levels), the most circular version is
    kept.  This gives the most accurate centroid for each real hole.

    Returns a list of blob dicts sorted by circularity (most circular first).
    """
    collected: List[Dict] = []
    for attempt in range(10):
        alpha = 1.0 + attempt * 0.1
        g     = cv2.convertScaleAbs(gray, alpha=alpha)
        for inverted in (False, True):
            gp = (255 - g) if inverted else g
            _, binary = cv2.threshold(gp, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            for b in _extract_blobs(binary, img_area):
                # Find an existing blob at the same position.
                dup_idx = -1
                for i, e in enumerate(collected):
                    if (abs(b["cx"] - e["cx"]) < dedup_px
                            and abs(b["cy"] - e["cy"]) < dedup_px):
                        dup_idx = i
                        break
                if dup_idx == -1:
                    collected.append(b)
                elif b["circ"] > collected[dup_idx]["circ"]:
                    # Keep the more circular detection of this hole.
                    collected[dup_idx] = b

    collected.sort(key=lambda b: b["circ"], reverse=True)
    return collected


def detect_markers(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Find the 4 corner markers.

    Approach:
      1. Collect every circular hole candidate (same routine "find all holes"
         uses).
      2. Find the 4 holes that form the largest valid convex quadrilateral
         which ENCLOSES all the other detected holes.  The frame corners are
         the only four points that contain every interior hole (gamepad
         buttons, logos, stray marks) inside their quad, so distractors — even
         ones far from the image centre, like a hole on a document below the
         frame — are rejected automatically.

    Returns (4, 2) float32 ordered TL/TR/BR/BL, or None.
    """
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w     = gray.shape
    img_area = float(h * w)
    min_side = max(30, min(w, h) * 0.10)

    blobs = _collect_all_blobs(gray, img_area)
    if len(blobs) < 4:
        return None

    return _select_corner_quad(blobs, min_side)


def _select_corner_quad(
    blobs: List[Dict],
    min_side: float,
    enclose_tol: float = 0.02,
) -> Optional[np.ndarray]:
    """
    Choose the 4 holes that form the largest valid convex quadrilateral
    enclosing all other holes.

    Strategy
    --------
    The four frame corners are, by definition, the convex-hull extremes of the
    hole set, and every other hole lies inside the quad they form.  So:

      1. Compute the convex hull of all hole centres.
      2. Prefer candidate corners from the hull (there are usually only a
         handful), but fall back to all holes if the hull has < 4 points.
      3. Among every 4-combination, keep those that (a) form a valid convex
         quad under perspective and (b) contain all *other* holes inside.
      4. Of those, return the one with the largest area.

    *enclose_tol* allows a hole to sit a hair outside the quad edge (as a
    fraction of the quad's diagonal) to tolerate centroid noise.
    """
    from itertools import combinations

    pts = np.array([(b["cx"], b["cy"]) for b in blobs], dtype=np.float32)
    n   = len(pts)

    # Indices to consider as potential corners: the convex hull points.
    try:
        hull = cv2.convexHull(pts, returnPoints=False).ravel().tolist()
    except Exception:
        hull = list(range(n))
    corner_pool = hull if len(hull) >= 4 else list(range(n))

    # Diagonal scale for the enclosure tolerance.
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    tol_px = max(2.0, span * enclose_tol)

    best_pts  = None
    best_area = -1.0

    for combo in combinations(corner_pool, 4):
        quad = _order_points(pts[list(combo)])

        ok, _ = _quad_validity(quad, min_side)
        if not ok:
            continue

        # All holes NOT in this combo must lie inside the quad.
        if not _encloses_all(quad, pts, set(combo), tol_px):
            continue

        area = _quad_area(quad)
        if area > best_area:
            best_area = area
            best_pts  = quad

    # Fallback: if no enclosing quad was found (e.g. only 4 holes total, or
    # noise pushed one corner), accept the largest valid quad regardless of
    # enclosure.
    if best_pts is None:
        for combo in combinations(corner_pool, 4):
            quad = _order_points(pts[list(combo)])
            ok, _ = _quad_validity(quad, min_side)
            if not ok:
                continue
            area = _quad_area(quad)
            if area > best_area:
                best_area = area
                best_pts  = quad

    return best_pts


def _encloses_all(
    quad: np.ndarray,
    pts: np.ndarray,
    exclude_idx: set,
    tol_px: float,
) -> bool:
    """
    Return True if every point in *pts* whose index is not in *exclude_idx*
    lies inside (or within tol_px of) the convex quadrilateral *quad*.
    """
    contour = quad.astype(np.float32).reshape((-1, 1, 2))
    for i in range(len(pts)):
        if i in exclude_idx:
            continue
        # measureDist=True returns signed distance: >0 inside, <0 outside.
        d = cv2.pointPolygonTest(contour, (float(pts[i][0]), float(pts[i][1])), True)
        if d < -tol_px:
            return False
    return True


def _quad_area(pts: np.ndarray) -> float:
    """Shoelace area of an ordered quadrilateral."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(
        x[0]*y[1] - x[1]*y[0]
        + x[1]*y[2] - x[2]*y[1]
        + x[2]*y[3] - x[3]*y[2]
        + x[3]*y[0] - x[0]*y[3]
    )


def _quad_validity(
    ordered: np.ndarray,
    min_side: float,
    max_aspect: float = 4.0,
) -> Tuple[bool, float]:
    """
    Decide whether 4 ordered points (TL, TR, BR, BL) form a sensible corner
    quadrilateral that could be a square/rectangle under perspective.

    Returns (is_valid, geometry_score) where lower geometry_score is better.
    Accepts parallelograms, diamonds and trapezoids; rejects crossed,
    collinear, too-thin, or non-convex sets.
    """
    sides = [
        float(np.linalg.norm(ordered[(i+1) % 4] - ordered[i]))
        for i in range(4)
    ]
    if min(sides) < min_side:
        return False, 9.9

    # Convexity: every cross product of consecutive edges must share one sign.
    signs = []
    for i in range(4):
        a = ordered[i]
        b = ordered[(i+1) % 4]
        c = ordered[(i+2) % 4]
        e1 = b - a
        e2 = c - b
        cross = e1[0]*e2[1] - e1[1]*e2[0]
        signs.append(cross)
    pos = sum(1 for s in signs if s > 0)
    neg = sum(1 for s in signs if s < 0)
    if pos != 0 and neg != 0:
        return False, 9.9          # non-convex or self-intersecting

    # Corner angles must be within a sane range (40–140 deg) to allow skew but
    # reject near-collinear corners.
    angle_pen = 0.0
    for i in range(4):
        v1 = ordered[(i-1) % 4] - ordered[i]
        v2 = ordered[(i+1) % 4] - ordered[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return False, 9.9
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        ang   = np.degrees(np.arccos(cos_a))
        if ang < 40 or ang > 140:
            return False, 9.9
        angle_pen += abs(cos_a)    # 0 at 90 deg
    angle_pen /= 4.0

    # Aspect ratio of opposite-side averages.
    avg_w = (sides[0] + sides[2]) / 2.0
    avg_h = (sides[1] + sides[3]) / 2.0
    if min(avg_w, avg_h) == 0:
        return False, 9.9
    if max(avg_w, avg_h) / min(avg_w, avg_h) > max_aspect:
        return False, 9.9

    # Opposite-side consistency (perspective keeps these fairly close).
    side_err0 = abs(sides[0] - sides[2]) / max(sides[0], sides[2], 1.0)
    side_err1 = abs(sides[1] - sides[3]) / max(sides[1], sides[3], 1.0)

    geom = side_err0 + side_err1 + angle_pen
    return True, geom


def find_all_holes(image: np.ndarray, max_holes: int = 40) -> List[Tuple[float, float, float]]:
    """
    Find every plausible circular hole/marker in the image, across both
    polarities and several contrast levels.

    Unlike detect_markers(), this makes no attempt to choose which 4 are the
    real corners – it returns all candidates so the user can pick.

    Returns
    -------
    A list of (x, y, radius) tuples, sorted by circularity (best first),
    deduplicated by position and capped at *max_holes*.
    """
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w     = gray.shape
    img_area = float(h * w)

    collected = _collect_all_blobs(gray, img_area)
    collected = collected[:max_holes]

    result: List[Tuple[float, float, float]] = []
    for b in collected:
        radius = max(4.0, (b["area"] / np.pi) ** 0.5)
        result.append((b["cx"], b["cy"], radius))
    return result


def detect_inner_boundary(
    warped: np.ndarray,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Find the rectangular inner opening of the frame in a perspective-corrected
    image.

    Returns
    -------
    (x, y, w, h) in pixels  --  or None on failure.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    ih, iw = gray.shape
    img_area = float(ih * iw)
    best_rect: Optional[Tuple[int, int, int, int]] = None
    best_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Inner boundary should be a meaningful fraction of the corrected image.
        if not (img_area * 0.04 <= area <= img_area * 0.88):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4:
            continue
        x, y, rw, rh = cv2.boundingRect(approx)
        # Must not hug the image border.
        if x < 3 or y < 3 or (x + rw) > iw - 3 or (y + rh) > ih - 3:
            continue
        rect_area = float(rw * rh)
        if rect_area > best_area:
            best_area = rect_area
            best_rect = (x, y, rw, rh)

    return best_rect


def detect_frame_boundaries(
    warped: np.ndarray,
) -> Tuple[Optional[Tuple[int,int,int,int]], Optional[Tuple[int,int,int,int]]]:
    """
    Find both the inner opening and the outer edge of the frame in a
    perspective-corrected image.

    Collects all 4-vertex rectangular contours, sorts by area, then assigns
    the largest as the outer boundary and the next-largest that sits fully
    inside it as the inner boundary.

    Returns
    -------
    (inner_roi, outer_roi)  --  each is (x, y, w, h) or None.
    """
    gray    = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 30, 100)
    kernel  = np.ones((3, 3), np.uint8)
    edges   = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    ih, iw   = gray.shape
    img_area = float(ih * iw)

    rects: List[Tuple[int,int,int,int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (img_area * 0.02 <= area <= img_area * 0.95):
            continue
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4:
            continue
        x, y, rw, rh = cv2.boundingRect(approx)
        if x < 2 or y < 2 or (x + rw) > iw - 2 or (y + rh) > ih - 2:
            continue
        rects.append((x, y, rw, rh))

    rects.sort(key=lambda r: r[2] * r[3], reverse=True)   # largest first

    outer_roi: Optional[Tuple[int,int,int,int]] = None
    inner_roi: Optional[Tuple[int,int,int,int]] = None

    for rect in rects:
        if outer_roi is None:
            outer_roi = rect
        else:
            ox, oy, ow, oh = outer_roi
            x,  y,  w,  h  = rect
            if x >= ox and y >= oy and (x+w) <= (ox+ow) and (y+h) <= (oy+oh):
                inner_roi = rect
                break

    # If only one rectangle was found and it looks small, it is probably the
    # inner opening rather than the outer frame edge.
    if outer_roi is not None and inner_roi is None:
        x, y, w, h = outer_roi
        if (w * h) / img_area < 0.55:
            inner_roi = outer_roi
            outer_roi = None

    return inner_roi, outer_roi


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_blobs(binary: np.ndarray, img_area: float) -> List[Dict]:
    """Return a list of blob dicts from a thresholded image."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    blobs: List[Dict] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (img_area * 0.0002 <= area <= img_area * 0.025):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim == 0:
            continue
        circularity = 4.0 * np.pi * area / (perim ** 2)
        if circularity < 0.25:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        blobs.append({
            "cx": M["m10"] / M["m00"],
            "cy": M["m01"] / M["m00"],
            "area": area,
            "circ": circularity,
        })
    return blobs


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL by coordinate sums and differences."""
    pts  = pts.astype(np.float32)
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]      # TL: smallest x+y
    rect[2] = pts[np.argmax(s)]      # BR: largest  x+y
    rect[1] = pts[np.argmin(diff)]   # TR: smallest x-y
    rect[3] = pts[np.argmax(diff)]   # BL: largest  x-y
    return rect
