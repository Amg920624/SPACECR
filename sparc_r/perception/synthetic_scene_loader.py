"""Render synthetic puzzle scenes to images and load pieces from them.

This module bridges the simulation and the perception stack: it can render a
:class:`PuzzleScene` as the kind of RGB image an overhead camera would
capture (scattered pieces on a dark background), which the
:mod:`piece_detector` then re-detects. It also offers a direct loader that
skips pixel-level perception entirely — useful for testing the reasoning
pipeline in isolation.
"""

from __future__ import annotations

import numpy as np
import cv2

from sparc_r.api.schemas import Piece
from sparc_r.simulation.puzzle_generator import PuzzleScene

BACKGROUND_COLOR = (24, 24, 28)


def render_scene_image(scene: PuzzleScene) -> np.ndarray:
    """Render scattered pieces onto a canvas as an overhead-camera image.

    Each piece is drawn at its current centroid/orientation with its texture
    warped from the solved-image crop, clipped by its contour.
    """
    w, h = scene.scatter_area
    canvas = np.full((h, w, 3), BACKGROUND_COLOR, dtype=np.uint8)
    s = scene.piece_size

    for piece in scene.pieces:
        crop = scene.piece_images[piece.piece_id]
        # Pad the crop so tabs (which extend outside the square) keep texture.
        pad = int(s * 0.2)
        padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

        angle = piece.orientation
        cx, cy = piece.centroid
        # Rotate the padded crop and paste it centered on the centroid.
        center = (padded.shape[1] / 2.0, padded.shape[0] / 2.0)
        rot = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated = cv2.warpAffine(padded, rot, (padded.shape[1], padded.shape[0]))

        # Mask from the piece contour, transformed into the rotated-crop frame.
        mask = np.zeros(rotated.shape[:2], dtype=np.uint8)
        th = np.radians(angle)
        cos_t, sin_t = np.cos(th), np.sin(th)
        pts = []
        for x, y in piece.contour:
            lx, ly = x - cx, y - cy  # local, scene frame (already rotated? no:
            # contours are stored in canonical orientation at the centroid)
            rx = lx * cos_t - ly * sin_t
            ry = lx * sin_t + ly * cos_t
            pts.append([rx + center[0], ry + center[1]])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)

        x0 = int(cx - center[0])
        y0 = int(cy - center[1])
        x1, y1 = x0 + rotated.shape[1], y0 + rotated.shape[0]
        sx0, sy0 = max(0, -x0), max(0, -y0)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        region = canvas[y0:y1, x0:x1]
        sub_rot = rotated[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
        sub_mask = mask[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)] > 0
        region[sub_mask] = sub_rot[sub_mask]

    return canvas


def load_pieces_direct(scene: PuzzleScene) -> list[Piece]:
    """Bypass pixel perception: return the scene's pieces as ground objects.

    Edge types and color profiles come from the generator, so the reasoning
    pipeline can be exercised independently of detector quality.
    """
    return list(scene.pieces)
