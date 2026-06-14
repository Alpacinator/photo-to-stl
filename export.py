"""
export.py
Exports the traced contour as SVG (2-D outline at real-world scale) or
as an STL (contour extruded to a given thickness).
"""

import numpy as np
from typing import Optional


def export_svg(
    contour: np.ndarray,
    scale_px_per_mm: float,
    output_path: str,
    padding_mm: float = 5.0,
) -> bool:
    """
    Write the contour as an SVG file.

    The SVG uses millimetres as its unit system so the file prints or
    laser-cuts at the correct physical size without any rescaling.

    Parameters
    ----------
    contour         : (N, 1, 2) or (N, 2) contour in corrected-image pixels
    scale_px_per_mm : pixels per millimetre used during correction
    output_path     : destination .svg path
    padding_mm      : white space added around the shape

    Returns True on success.
    """
    pts = contour.reshape(-1, 2).astype(float) / scale_px_per_mm

    min_xy = pts.min(axis=0)
    pts -= min_xy
    pts += padding_mm

    w = float(pts[:, 0].max()) + padding_mm
    h = float(pts[:, 1].max()) + padding_mm

    move = f"M {pts[0, 0]:.4f},{pts[0, 1]:.4f}"
    lines = " ".join(f"L {p[0]:.4f},{p[1]:.4f}" for p in pts[1:])
    d = f"{move} {lines} Z"

    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg"\n'
        f'     width="{w:.4f}mm" height="{h:.4f}mm"\n'
        f'     viewBox="0 0 {w:.4f} {h:.4f}">\n'
        f'  <path d="{d}" fill="none" stroke="black" stroke-width="0.5"/>\n'
        "</svg>\n"
    )

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg)
        return True
    except OSError:
        return False


def export_stl(
    contour: np.ndarray,
    scale_px_per_mm: float,
    thickness_mm: float,
    output_path: str,
) -> tuple[bool, str]:
    """
    Extrude the contour to *thickness_mm* and write an STL file.

    Requires trimesh and shapely.

    Returns (success, error_message).
    """
    try:
        import trimesh
        import shapely.geometry as sg
    except ImportError:
        return False, "trimesh and shapely are required for STL export.\nRun: pip install trimesh shapely"

    pts = contour.reshape(-1, 2).astype(float) / scale_px_per_mm

    polygon = sg.Polygon(pts)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty:
        return False, "Polygon is invalid and could not be repaired."

    try:
        shape_mesh = trimesh.creation.extrude_polygon(polygon, height=thickness_mm)
        shape_mesh.export(output_path)
        return True, ""
    except Exception as exc:
        return False, str(exc)
