"""Orchestrates all encoders: fills a Piece's embeddings in place.

This is the single entry point the pipeline calls after perception, so the
set of active encoders (and their dimensions) is controlled here + config.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sparc_r.api.schemas import Piece
from sparc_r.encoders.color_encoder import encode_color
from sparc_r.encoders.shape_encoder import encode_shape
from sparc_r.encoders.visual_encoder import encode_visual


def encode_piece(
    piece: Piece,
    piece_image: Optional[np.ndarray] = None,
    shape_dim: int = 16,
    color_dim: int = 12,
    visual_dim: int = 8,
) -> Piece:
    """Compute shape, color and visual embeddings for one piece (in place)."""
    piece.shape_embedding = encode_shape(piece.contour, dim=shape_dim)
    piece.color_embedding = encode_color(piece.edge_color_profiles, dim=color_dim)
    piece.visual_embedding = encode_visual(piece_image, dim=visual_dim)
    return piece


def encode_pieces(
    pieces: list[Piece],
    piece_images: Optional[dict[str, np.ndarray]] = None,
    shape_dim: int = 16,
    color_dim: int = 12,
    visual_dim: int = 8,
) -> list[Piece]:
    """Encode a whole scene's worth of pieces."""
    piece_images = piece_images or {}
    for piece in pieces:
        encode_piece(
            piece,
            piece_image=piece_images.get(piece.piece_id),
            shape_dim=shape_dim,
            color_dim=color_dim,
            visual_dim=visual_dim,
        )
    return pieces
