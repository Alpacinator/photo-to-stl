"""
tracing.py
Isolates and traces the object contour inside the calibration frame opening.

Two ways to select the object:
  * trace_object()      - automatic largest-contour detection (legacy)
  * flood_select()      - click-to-select via flood fill, with island filling
                          and contour extraction from an accumulated mask
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple


# ===========================================================================
# Click-to-select (flood fill) API
# ===========================================================================

def segment_regions(
    image: np.ndarray,
    roi: Tuple[int, int, int, int],
    fineness: int = 50,
) -> Tuple[np.ndarray, int]:
    """
    Segment the inside-frame area into distinct regions ("planes") using a
    watershed over the edge map.

    Parameters
    ----------
    image    : BGR perspective-corrected image
    roi      : (x, y, w, h) inner boundary; only this area is segmented
    fineness : 0-100, higher splits into more (smaller) regions

    Returns
    -------
    (labels, n_labels) where labels is an int32 array the size of the full
    image.  Pixels outside the ROI are 0; regions inside are 1..n_labels.
    """
    h, w = image.shape[:2]
    x, y, rw, rh = roi
    labels_full = np.zeros((h, w), np.int32)

    crop = image[y:y+rh, x:x+rw]
    if crop.size == 0:
        return labels_full, 0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge map -> the watershed "ridges".
    f  = max(0, min(100, fineness))
    hi = int(40 + (1.0 - f / 100.0) * 160)
    lo = max(5, hi // 2)
    edges = cv2.Canny(blur, lo, hi)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    # Sure foreground = areas far from any edge (distance transform peaks).
    inv = cv2.bitwise_not(edges)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    if dist.max() > 0:
        # Higher fineness -> lower seed threshold -> more seeds -> more regions.
        thresh_frac = 0.6 - (f / 100.0) * 0.45     # 0.6 .. 0.15
        _, sure_fg = cv2.threshold(dist, thresh_frac * dist.max(), 255, 0)
    else:
        sure_fg = np.zeros_like(gray)
    sure_fg = sure_fg.astype(np.uint8)

    # Connected components of the sure-foreground become watershed seeds.
    n_seeds, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1            # background marker must be 1, not 0

    # Unknown = the edge ridges themselves.
    markers[edges > 0] = 0

    crop_bgr = crop.copy()
    cv2.watershed(crop_bgr, markers)
    # markers now: -1 on boundaries, 1 = (former bg), 2.. = regions.

    # Relabel to a compact 1..n inside the ROI; assign boundary pixels to a
    # neighbour so there are no -1 gaps in the final labelling.
    markers[markers == -1] = 1
    crop_labels = markers.astype(np.int32)

    # Compact the labels.
    uniq = np.unique(crop_labels)
    remap = {old: i + 1 for i, old in enumerate(uniq)}
    compact = np.zeros_like(crop_labels)
    for old, new in remap.items():
        compact[crop_labels == old] = new

    labels_full[y:y+rh, x:x+rw] = compact
    return labels_full, len(uniq)


def region_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    included: set,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Paint a colour overlay of the segmented regions.

    Included regions are tinted green; other regions get distinct hues so the
    segmentation is visible.  Returns a new BGR image.
    """
    vis = image.copy()
    n = int(labels.max())
    if n == 0:
        return vis

    # Distinct hues for non-included regions.
    rng = np.linspace(0, 179, n + 1).astype(np.uint8)
    overlay = np.zeros_like(vis)
    for lab in range(1, n + 1):
        m = labels == lab
        if not m.any():
            continue
        if lab in included:
            overlay[m] = (0, 200, 0)          # green = selected
        else:
            hsv = np.uint8([[[rng[lab], 140, 200]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            overlay[m] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    inside = labels > 0
    vis[inside] = (vis[inside] * (1 - alpha) + overlay[inside] * alpha).astype(np.uint8)
    return vis


def guess_object_regions(
    labels: np.ndarray,
    roi: Tuple[int, int, int, int],
) -> set:
    """
    Automatic first guess at which regions are object vs background.

    Background regions tend to (a) touch the ROI border along a large fraction
    of their own boundary, and (b) be large.  Object regions sit more centrally.
    We mark a region as background if a meaningful fraction of the ROI-border
    pixels belong to it; everything else is object.
    """
    x, y, w, h = roi
    n = int(labels.max())
    if n == 0:
        return set()

    crop = labels[y:y+h, x:x+w]
    ch, cw = crop.shape

    # All border pixels of the ROI.
    border_labels = np.concatenate([
        crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]
    ])
    total_border = max(1, len(border_labels))

    # Regions that own a notable share of the border are background.
    background = set()
    for lab in range(1, n + 1):
        share = int((border_labels == lab).sum()) / total_border
        if share > 0.10:
            background.add(lab)

    # Object = every region that exists inside and is not background.
    object_regions = set()
    for lab in range(1, n + 1):
        if lab in background:
            continue
        if int((crop == lab).sum()) > 0:
            object_regions.add(lab)
    return object_regions


def labels_to_mask(labels: np.ndarray, included: set) -> Optional[np.ndarray]:
    """Build a 0/255 mask from the set of included region labels."""
    if not included:
        return None
    mask = np.zeros(labels.shape, np.uint8)
    for lab in included:
        mask[labels == lab] = 255
    if int((mask > 0).sum()) == 0:
        return None
    return mask


def edge_region(
    image: np.ndarray,
    seed: Tuple[int, int],
    sensitivity: int,
) -> Optional[np.ndarray]:
    """
    Select a region by edge detection: find edges, treat them as walls, and
    flood-fill the area containing *seed* up to those walls.

    Good for objects whose boundary is well-defined but whose interior varies
    in colour (where a plain colour flood would stop too early).

    Parameters
    ----------
    image       : BGR image
    seed        : (x, y) click location
    sensitivity : edge sensitivity 0-100.  Higher finds fainter edges.

    Returns
    -------
    uint8 mask (H x W, 0/255) of the enclosed region, or None.
    """
    h, w = image.shape[:2]
    sx, sy = int(round(seed[0])), int(round(seed[1]))
    if not (0 <= sx < w and 0 <= sy < h):
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # sensitivity (0-100) -> Canny thresholds.  Higher = more edges detected.
    s = max(0, min(100, sensitivity))
    hi = int(40 + (1.0 - s / 100.0) * 160)   # 40..200
    lo = max(5, hi // 2)
    edges = cv2.Canny(blur, lo, hi)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    barrier = np.zeros((h + 2, w + 2), np.uint8)
    barrier[1:-1, 1:-1] = (edges > 0).astype(np.uint8)

    if barrier[sy + 1, sx + 1] != 0:
        # Seed landed on an edge; nudge to a nearby non-edge pixel.
        found = False
        for r in range(1, 8):
            for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r)):
                nx, ny = sx + dx, sy + dy
                if 0 <= nx < w and 0 <= ny < h and barrier[ny + 1, nx + 1] == 0:
                    sx, sy, found = nx, ny, True
                    break
            if found:
                break
        if not found:
            return None

    fill_mask = barrier.copy()
    cv2.floodFill(np.zeros((h, w), np.uint8), fill_mask, (sx, sy), 255,
                  flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY)

    region = ((fill_mask[1:-1, 1:-1] == 255) & (barrier[1:-1, 1:-1] == 0))
    out = region.astype(np.uint8) * 255

    # If the fill covered almost the whole image, the boundary wasn't closed.
    if out.sum() / 255 > (h * w) * 0.92:
        return None
    return out


def flood_region(
    image: np.ndarray,
    seed: Tuple[int, int],
    tolerance: int,
) -> Optional[np.ndarray]:
    """
    Flood-fill the region of similar colour starting at *seed* (x, y).

    Works the same whether the click lands on a flat plane (fills the plane)
    or near an edge (fills the region on whichever side the seed sits).

    Parameters
    ----------
    image     : BGR image (the perspective-corrected frame)
    seed      : (x, y) click location in image pixels
    tolerance : per-channel colour tolerance (0-255).  Larger spreads further.

    Returns
    -------
    uint8 mask (same H x W as image, values 0 or 255) of the filled region,
    or None if the seed is out of bounds.
    """
    h, w = image.shape[:2]
    sx, sy = int(round(seed[0])), int(round(seed[1]))
    if not (0 <= sx < w and 0 <= sy < h):
        return None

    # floodFill needs a mask 2 px larger than the image.
    mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    lo = (tolerance,) * 3
    hi = (tolerance,) * 3
    cv2.floodFill(image.copy(), mask, (sx, sy), 0, lo, hi, flags)

    region = mask[1:-1, 1:-1] * 255
    return region.astype(np.uint8)


def fill_islands(mask: np.ndarray) -> np.ndarray:
    """
    Fill interior holes/islands in *mask* so the selection is solid.

    Any background region fully enclosed by the selection (interior buttons,
    logos, specular spots) is absorbed into it.  The outer background is left
    untouched.
    """
    h, w = mask.shape[:2]
    filled = mask.copy()
    # Flood the outer background from a border pixel; whatever is NOT reached is
    # an interior hole, which we then add to the mask.
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = cv2.bitwise_not(filled)
    cv2.floodFill(inv, ff, (0, 0), 0)
    # inv now has interior holes still white (255); OR them into the mask.
    holes = inv
    return cv2.bitwise_or(filled, holes)


def mask_to_contour(
    mask: np.ndarray,
    smooth_amount: int = 0,
    straight_tol: float = 3.0,
) -> Optional[np.ndarray]:
    """
    Extract the outer contour of a selection mask, optionally smoothed.

    Returns (N, 1, 2) int32 contour in image coordinates, or None if empty.
    """
    solid = fill_islands(mask)

    # A light open/close cleans ragged edges before contour extraction.
    k = np.ones((3, 3), np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k, iterations=2)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN,  k, iterations=1)

    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 20:
        return None

    if smooth_amount > 0:
        cnt = _smooth_contour(cnt, smooth_amount, straight_tol)
    return cnt


def suggest_tolerance(image: np.ndarray, seed: Tuple[int, int]) -> int:
    """
    Suggest a flood tolerance for a click at *seed* by growing the tolerance
    until the filled region stops changing much, then backing off slightly.

    Returns an integer tolerance in 0-255.
    """
    h, w = image.shape[:2]
    sx, sy = int(round(seed[0])), int(round(seed[1]))
    if not (0 <= sx < w and 0 <= sy < h):
        return 24

    prev_area = 0
    chosen = 24
    img_area = float(h * w)
    for tol in range(8, 80, 6):
        m = flood_region(image, seed, tol)
        if m is None:
            break
        area = float((m > 0).sum())
        # Stop just before the fill blows out to cover most of the image
        # (which would mean it leaked into the background).
        if area > img_area * 0.85:
            break
        # If growth between steps is small, we've found a stable plateau.
        if prev_area > 0 and area < prev_area * 1.08:
            chosen = tol
            break
        prev_area = area
        chosen = tol
    return chosen


# ===========================================================================
# Legacy automatic tracing
# ===========================================================================

def trace_object(
    image: np.ndarray,
    roi: Tuple[int, int, int, int],
    simplify_epsilon: float = 1.0,
    threshold_bias: int = 0,
    inset_frac: float = 0.03,
    smooth_amount: int = 0,
    corner_threshold: float = 60.0,
) -> Optional[np.ndarray]:
    """
    Find the object contour inside *roi* (x, y, w, h).

    The ROI is first inset slightly so the frame's inner edge is not picked up
    as the object.  Both threshold polarities are tried; for each, the largest
    contour that is NOT essentially the whole ROI is kept, and the better of
    the two is returned.

    Parameters
    ----------
    image             : perspective-corrected BGR image
    roi               : (x, y, w, h) inner boundary in image pixels
    simplify_epsilon  : Douglas-Peucker tolerance (0 = off)
    threshold_bias    : offset applied to the Otsu threshold before binarising
    inset_frac        : fraction of each side trimmed off the ROI before tracing
    smooth_amount     : contour smoothing window (0 = off).  Higher values round
                        curved edges more.  Detected straight edges and the
                        corners between them are preserved.
    corner_threshold  : straightness tolerance in pixels.  Runs of contour
                        points that stay within this distance of a fitted line
                        are treated as straight edges, kept perfectly straight,
                        and not smoothed.  Corners emerge where straight edges
                        meet.  Higher values detect straight edges more
                        aggressively.

    Returns
    -------
    Contour array (N, 1, 2) in full-image coordinates, or None.
    """
    x, y, w, h = roi

    # Inset the ROI to stay clear of the frame's inner edge.
    ix = int(round(w * inset_frac))
    iy = int(round(h * inset_frac))
    cx0, cy0 = x + ix, y + iy
    cw, ch   = max(1, w - 2 * ix), max(1, h - 2 * iy)

    crop    = image[cy0: cy0 + ch, cx0: cx0 + cw]
    if crop.size == 0:
        return None
    gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    candidates: List[np.ndarray] = []
    for invert in (False, True):
        g   = (255 - blurred) if invert else blurred
        cnt = _find_object_contour(g, cw, ch, simplify_epsilon, threshold_bias)
        if cnt is not None:
            candidates.append(cnt)

    if not candidates:
        return None

    # Of the valid candidates, take the one with the largest area.
    best = max(candidates, key=cv2.contourArea)

    # Smooth curved edges while keeping sharp corners crisp.
    if smooth_amount > 0:
        best = _smooth_contour(best, smooth_amount, corner_threshold)

    # Translate from inset-crop coordinates back to full image.
    return best + np.array([[[cx0, cy0]]])


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_object_contour(
    gray: np.ndarray,
    w: int,
    h: int,
    epsilon: float,
    threshold_bias: int,
) -> Optional[np.ndarray]:
    """
    Threshold *gray*, then return the largest external contour that looks like
    a real object: at least 0.5 % of the ROI area but not more than ~92 % (a
    contour covering nearly the whole ROI is the background, not the object).
    """
    otsu_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = int(np.clip(otsu_val + threshold_bias, 0, 254))
    _, thresh = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)

    k = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  k, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    roi_area = float(w * h)
    min_area = roi_area * 0.005
    max_area = roi_area * 0.92

    # Sort largest first, return the first that fits the object size window
    # and does not touch the crop border on all sides (which indicates the
    # background region rather than a discrete object).
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < min_area:
            break          # everything smaller will also be too small
        if area > max_area:
            continue       # this is the background fill; skip it
        if _touches_all_borders(cnt, w, h):
            continue
        return _simplify(cnt, epsilon)

    return None


def _touches_all_borders(cnt: np.ndarray, w: int, h: int, margin: int = 2) -> bool:
    """True if the contour's bounding box spans essentially the whole crop."""
    x, y, bw, bh = cv2.boundingRect(cnt)
    return (x <= margin and y <= margin
            and (x + bw) >= (w - margin) and (y + bh) >= (h - margin))


def _simplify(cnt: np.ndarray, epsilon: float) -> np.ndarray:
    if epsilon > 0:
        peri = cv2.arcLength(cnt, True)
        return cv2.approxPolyDP(cnt, epsilon * peri / 1000.0, True)
    return cnt


def _smooth_contour(
    contour: np.ndarray,
    smooth_amount: int,
    straight_tol: float,
) -> np.ndarray:
    """
    Smooth a closed contour: detect genuinely straight edges and snap them to
    clean lines; smooth curved sections between them with a moving average.

    Straight edges are detected by their total turning angle over the run.  A
    truly straight segment turns very little; a curve accumulates turning.  The
    threshold is `straight_tol` degrees total turning across the run.  This
    reliably distinguishes a straight edge from a gentle arc, which the previous
    RMS-deviation approach could not.

    Parameters
    ----------
    contour       : (N, 1, 2) contour points
    smooth_amount : moving-average half-window for curved sections (>= 1)
    straight_tol  : max total turning angle in degrees to consider a run
                    straight.  Around 8-15 degrees works well in practice.

    Returns
    -------
    Smoothed (M, 1, 2) int32 contour.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 8 or smooth_amount < 1:
        return contour

    pts = _resample_closed(pts, max(n, 240))
    n = len(pts)

    # Pre-compute the unit tangent direction at each point.
    tangents = np.zeros((n, 2))
    for i in range(n):
        d = pts[(i + 1) % n] - pts[(i - 1) % n]
        length = np.linalg.norm(d)
        tangents[i] = d / length if length > 1e-6 else np.array([1.0, 0.0])

    # Angle between consecutive tangent vectors.
    turn = np.zeros(n)
    for i in range(n):
        t0 = tangents[i]
        t1 = tangents[(i + 1) % n]
        cos_a = np.clip(t0 @ t1, -1.0, 1.0)
        turn[i] = np.degrees(np.arccos(cos_a))   # 0 = no turn, 180 = reversal

    # Min straight run: at least n//40 points but not more than n//5.
    min_run = max(5, n // 40)
    max_run = max(min_run, n // 5)

    # Detect straight runs: expand from each point while cumulative turning
    # stays within straight_tol degrees.
    in_straight = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        cum = 0.0
        best = 0
        for length in range(1, max_run + 1):
            j = (i + length - 1) % n
            cum += turn[j]
            if cum > straight_tol:
                break
            if length >= min_run:
                best = length
        if best >= min_run:
            for k in range(best):
                in_straight[(i + k) % n] = True
            i += best
        else:
            i += 1

    # Snap straight-run points onto their least-squares line.
    out = pts.copy()
    k = 0
    while k < n:
        if not in_straight[k]:
            k += 1
            continue
        start = k
        while k < n and in_straight[k]:
            k += 1
        end = k - 1
        indices = list(range(start, end + 1))
        run_pts = pts[indices]
        centroid = run_pts.mean(axis=0)
        centered = run_pts - centroid
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        direction = Vt[0]
        for m in indices:
            t = float(np.dot(pts[m] - centroid, direction))
            out[m] = centroid + t * direction

    # Smooth curved sections; stop averaging at straight-run boundaries.
    win = int(smooth_amount)
    smoothed = out.copy()
    for idx in range(n):
        if in_straight[idx]:
            continue
        acc = np.zeros(2, dtype=np.float64)
        cnt_pts = 0
        for off in range(-win, win + 1):
            step = 1 if off > 0 else -1
            blocked = any(
                in_straight[(idx + step * mm) % n]
                for mm in range(1, abs(off) + 1)
            )
            if blocked:
                continue
            acc += out[(idx + off) % n]
            cnt_pts += 1
        if cnt_pts > 0:
            smoothed[idx] = acc / cnt_pts

    return smoothed.reshape(-1, 1, 2).astype(np.int32)



def _resample_closed(pts: np.ndarray, n_out: int) -> np.ndarray:
    """Resample a closed polygon to *n_out* roughly evenly-spaced points."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-6:
        return pts
    targets = np.linspace(0.0, total, n_out, endpoint=False)
    out = np.empty((n_out, 2), dtype=np.float64)
    j = 0
    for i, t in enumerate(targets):
        while j < len(cum) - 1 and cum[j + 1] < t:
            j += 1
        seg_len = cum[j + 1] - cum[j]
        frac = 0.0 if seg_len < 1e-6 else (t - cum[j]) / seg_len
        out[i] = closed[j] * (1 - frac) + closed[j + 1] * frac
    return out
