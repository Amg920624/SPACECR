"""Perception noise model: simulate detector errors on observed pieces.

A real overhead camera + segmenter never reports perfect edge colors or
side types. This module corrupts the *observed* piece attributes — edge
color profiles (Gaussian pixel noise) and edge type classifications
(tab/blank flips) — while the simulator's ground truth stays clean, exactly
like a detector mistake in a physical cell.

Apply **before** encoding (embeddings derive from the corrupted profiles).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sparc_r.api.schemas import EdgeType, Piece


def apply_perception_noise(
    pieces: list[Piece],
    color_sigma: float = 0.0,
    edge_flip_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> list[Piece]:
    """Corrupt observed edge colors and edge types in place.

    Parameters
    ----------
    color_sigma:
        Std-dev of Gaussian noise added to each RGB sample of every edge
        color profile (values clipped to [0, 1]). 0.05 ~ mild sensor noise;
        0.15 ~ poor lighting.
    edge_flip_prob:
        Probability of misclassifying each tab/blank side as its opposite
        (flat border edges are left alone: a straight edge is rarely
        mistaken for a bump in practice).
    """
    rng = rng or np.random.default_rng(0)
    for piece in pieces:
        if color_sigma > 0.0:
            for side, profile in piece.edge_color_profiles.items():
                noisy = np.asarray(profile, dtype=np.float64)
                noisy = noisy + rng.normal(0.0, color_sigma, size=noisy.shape)
                piece.edge_color_profiles[side] = np.clip(noisy, 0.0, 1.0).tolist()
        if edge_flip_prob > 0.0:
            for side, etype in list(piece.edge_features.items()):
                if etype == EdgeType.FLAT:
                    continue
                if rng.random() < edge_flip_prob:
                    piece.edge_features[side] = (
                        EdgeType.BLANK if etype == EdgeType.TAB else EdgeType.TAB
                    )
    return pieces
