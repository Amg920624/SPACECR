"""Piece detection from RGB images (Stage 1: synthetic renders).

Segments pieces from a dark background, extracts contours, centroids,
bounding boxes, orientation estimates and per-side edge classifications, and
returns :class:`~sparc_r.api.schemas.Piece` objects ready for encoding.

Designed for the controlled synthetic scenes of Stage 1; Stage 2 (real
overhead camera) will swap the threshold segmentation for a learned or
depth-assisted segmenter behind the same ``detect_pieces`` interface.
"""

from __future__ import annotations

import cv2
import numpy as np

from sparc_r.api.schemas import Piece, PieceStatus
from sparc_r.perception.contour_extractor import classify_sides, estimate_orientation

MIN_PIECE_AREA = 400.0  # px^2 — reject specks


def detect_pieces(
    image: np.ndarray, background_threshold: int = 40
) -> list[Piece]:
    """Detect puzzle pieces in an RGB image.

    Parameters
    ----------
    image:
        RGB uint8 image with pieces on a dark background.
    background_threshold:
        Grayscale value below which pixels count as background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, background_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    pieces: list[Piece] = []
    idx = 0
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_PIECE_AREA:
            continue
        cnt = cnt.reshape(-1, 2)
        m = cv2.moments(cnt.astype(np.float32))
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        x, y, w, h = cv2.boundingRect(cnt.astype(np.int32))
        orientation = estimate_orientation(cnt)
        edge_features = classify_sides(cnt, (cx, cy), orientation)

        pieces.append(
            Piece(
                piece_id=f"D_{idx:03d}",
                centroid=(float(cx), float(cy)),
                orientation=orientation,
                contour=[(float(px), float(py)) for px, py in cnt],
                bbox=(float(x), float(y), float(w), float(h)),
                edge_features=edge_features,
                status=PieceStatus.UNPLACED,
            )
        )
        idx += 1
    return pieces
