"""Color encoding from per-side edge color profiles.

The color embedding summarizes the piece's edge colors (mean and spread per
RGB channel per opposing-side pair), which is what matters for judging color
continuity across a mating edge.
"""

from __future__ import annotations

import numpy as np

from sparc_r.api.schemas import SIDES


def encode_color(edge_color_profiles: dict[str, list[list[float]]], dim: int = 12) -> list[float]:
    """Embedding from edge color profiles: per-side mean RGB (4 sides x 3)."""
    feats: list[float] = []
    for side in SIDES:
        profile = np.asarray(edge_color_profiles.get(side, []), dtype=np.float64)
        if profile.size == 0:
            feats.extend([0.0, 0.0, 0.0])
        else:
            feats.extend(profile.mean(axis=0).tolist())
    vec = np.asarray(feats)[:dim]
    if len(vec) < dim:
        vec = np.pad(vec, (0, dim - len(vec)))
    return vec.tolist()


def edge_profile_similarity(
    profile_a: list[list[float]], profile_b: list[list[float]]
) -> float:
    """Similarity in [0, 1] between two mating edge color profiles.

    Profiles are sampled in the solved frame (top/bottom left-to-right,
    left/right top-to-bottom), so two mating edges align index-to-index.
    """
    a = np.asarray(profile_a, dtype=np.float64)
    b = np.asarray(profile_b, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.5  # uninformative
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    return float(np.clip(1.0 - 2.0 * rmse, 0.0, 1.0))
