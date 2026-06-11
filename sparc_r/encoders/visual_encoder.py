"""Coarse visual appearance encoding.

Downsamples the piece's image crop to a tiny grayscale patch plus global
color statistics. Deliberately a placeholder with a clean interface: Stage 2
swaps this for a CNN/ViT feature extractor without touching callers.
"""

from __future__ import annotations

import numpy as np
import cv2


def encode_visual(piece_image: np.ndarray | None, dim: int = 8) -> list[float]:
    """Visual embedding from an RGB crop (or zeros when no crop exists)."""
    if piece_image is None or piece_image.size == 0:
        return [0.0] * dim
    img = piece_image.astype(np.float64) / 255.0
    gray = img.mean(axis=2)
    side = max(int(np.sqrt(max(dim - 2, 1))), 1)
    patch = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).ravel()
    stats = np.array([img.mean(), img.std()])
    vec = np.concatenate([patch, stats])[:dim]
    if len(vec) < dim:
        vec = np.pad(vec, (0, dim - len(vec)))
    return vec.tolist()
