"""Contour analysis: turn a raw piece contour into per-side edge features.

Given a closed contour from the detector, this module estimates the piece's
dominant orientation, splits the contour into four sides, and classifies each
side as ``tab`` / ``blank`` / ``flat`` by its signed deviation from the
piece's core square. This is intentionally simple — good enough for clean
synthetic scenes, and replaceable by a learned edge classifier in Stage 2.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from sparc_r.api.schemas import SIDES, EdgeType


def estimate_orientation(contour: np.ndarray) -> float:
    """Dominant orientation (degrees, in [0, 90)) via minimum-area rectangle."""
    rect = cv2.minAreaRect(contour.astype(np.float32))
    angle = rect[2]
    return float(angle % 90.0)


def _core_half_size(pts: np.ndarray) -> float:
    """Half side-length of the piece's core square from centered points.

    The four corners of a jigsaw piece always sit at ``(±half, ±half)`` and
    are the only points where ``min(|x|, |y|)`` reaches ``half`` (tab/blank
    bumps stay near a side's midline, so one coordinate is small there).
    """
    return float(np.max(np.minimum(np.abs(pts[:, 0]), np.abs(pts[:, 1]))))


def classify_sides(
    contour: np.ndarray, centroid: tuple[float, float], orientation: float = 0.0
) -> dict[str, EdgeType]:
    """Classify each side of a piece contour as tab / blank / flat.

    The contour is de-rotated to canonical orientation around the centroid.
    Each side is judged from the points in its angular cone (e.g. for the
    top side: ``|y| >= |x|`` and ``y < 0``): points beyond the core square
    wall mean a tab; points carved well inside the wall near the midline
    mean a blank; otherwise the side is flat.
    """
    pts = contour.astype(np.float64) - np.asarray(centroid)
    th = math.radians(-orientation)
    rot = np.array(
        [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
    )
    pts = pts @ rot.T

    half = _core_half_size(pts)
    tol = half * 0.12  # bump radius is ~0.24 * half

    # For each side: the outward axis coordinate and the cone selector.
    cones = {
        "top": (-pts[:, 1], (np.abs(pts[:, 1]) >= np.abs(pts[:, 0]) - 1e-9) & (pts[:, 1] < 0)),
        "bottom": (pts[:, 1], (np.abs(pts[:, 1]) >= np.abs(pts[:, 0]) - 1e-9) & (pts[:, 1] > 0)),
        "left": (-pts[:, 0], (np.abs(pts[:, 0]) >= np.abs(pts[:, 1]) - 1e-9) & (pts[:, 0] < 0)),
        "right": (pts[:, 0], (np.abs(pts[:, 0]) >= np.abs(pts[:, 1]) - 1e-9) & (pts[:, 0] > 0)),
    }
    lateral = {
        "top": pts[:, 0], "bottom": pts[:, 0], "left": pts[:, 1], "right": pts[:, 1]
    }

    result: dict[str, EdgeType] = {}
    for side in SIDES:
        outward, in_cone = cones[side]
        if not in_cone.any():
            result[side] = EdgeType.FLAT
            continue
        if outward[in_cone].max() > half + tol:
            result[side] = EdgeType.TAB
            continue
        # Blank: points near the side's midline pulled inside the wall.
        near_mid = in_cone & (np.abs(lateral[side]) < half * 0.5)
        carve = (half - outward[near_mid]).max() if near_mid.any() else 0.0
        result[side] = EdgeType.BLANK if carve > tol else EdgeType.FLAT
    return result


def contour_features(contour: np.ndarray) -> dict[str, float]:
    """Scalar shape descriptors used by the shape encoder."""
    contour = contour.astype(np.float32)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull)) or 1.0
    return {
        "area": area,
        "perimeter": perimeter,
        "compactness": 4 * math.pi * area / (perimeter**2 + 1e-9),
        "solidity": area / hull_area,
    }
