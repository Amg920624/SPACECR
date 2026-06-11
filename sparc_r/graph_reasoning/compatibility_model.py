"""Baseline (non-neural) pairwise compatibility scoring.

Deterministic, explainable scorer that judges how well side ``sa`` of piece A
would mate with side ``sb`` of piece B:

* geometric complementarity: tab mates blank; flat never mates (border edges
  face outward);
* color continuity: similarity of the two edge color profiles;
* shape consistency: similarity of the two pieces' shape embeddings.

This is the system's reasoning floor: the Spatial-GNN refines these scores,
it does not replace the explainable terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sparc_r.api.schemas import (
    SIDE_NORMAL_ANGLE,
    SIDE_NORMAL_VEC,
    SIDES,
    EdgeType,
    Piece,
)
from sparc_r.encoders.color_encoder import edge_profile_similarity


@dataclass
class MatingCandidate:
    """One scored way of mating two pieces edge-to-edge."""

    side_a: str
    side_b: str
    geometric_score: float
    color_score: float
    shape_score: float
    rotation: float       # required absolute rotation of A (B normalized to 0)
    dx: float             # A centroid offset from B centroid
    dy: float
    reasons: list[str] = field(default_factory=list)

    @property
    def compatibility(self) -> float:
        """Combined score in [0, 1]; geometry gates color/shape evidence."""
        if self.geometric_score <= 0.0:
            return 0.0
        return float(
            0.45 * self.geometric_score + 0.40 * self.color_score + 0.15 * self.shape_score
        )


# Observed edge types come from perception and can be wrong. A same-type
# (tab/tab or blank/blank) observation therefore gets a small non-zero score
# instead of a hard veto: the candidate stays proposable, ranked low, and
# memory-driven exploration can still reach it if better options fail.
# Flat edges keep the hard veto — a straight border edge is a reliable
# observation and genuinely never mates.
SAME_TYPE_SCORE = 0.15


def geometric_complement(edge_a: EdgeType, edge_b: EdgeType) -> float:
    """1.0 for tab/blank complements, small for same-type (possible
    misperception), 0 when a flat edge is involved."""
    if EdgeType.FLAT in (edge_a, edge_b):
        return 0.0
    return 1.0 if edge_a != edge_b else SAME_TYPE_SCORE


def shape_similarity(piece_a: Piece, piece_b: Piece) -> float:
    """Cosine-style similarity of shape embeddings in [0, 1]."""
    a = np.asarray(piece_a.shape_embedding, dtype=np.float64)
    b = np.asarray(piece_b.shape_embedding, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.5
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.5
    return float((1.0 + a @ b / (na * nb)) / 2.0)


def relative_pose_for_mating(side_a: str, side_b: str, piece_size: float) -> tuple[float, float, float]:
    """(dx, dy, rotation) placing A so its ``side_a`` mates B's ``side_b``.

    B is assumed normalized to orientation 0; rotation is the absolute
    orientation A must take so that ``side_a``'s normal opposes ``side_b``'s.
    """
    rotation = (SIDE_NORMAL_ANGLE[side_b] + 180.0 - SIDE_NORMAL_ANGLE[side_a]) % 360.0
    nx_, ny_ = SIDE_NORMAL_VEC[side_b]
    return nx_ * piece_size, ny_ * piece_size, rotation


def score_pair(
    piece_a: Piece, piece_b: Piece, piece_size: float
) -> list[MatingCandidate]:
    """Score every geometrically admissible side pairing of A onto B."""
    shape_s = shape_similarity(piece_a, piece_b)
    candidates: list[MatingCandidate] = []
    for sa in SIDES:
        ea = piece_a.edge_features.get(sa)
        if ea is None:
            continue
        for sb in SIDES:
            eb = piece_b.edge_features.get(sb)
            if eb is None:
                continue
            geo = geometric_complement(ea, eb)
            if geo <= 0.0:
                continue
            color = edge_profile_similarity(
                piece_a.edge_color_profiles.get(sa, []),
                piece_b.edge_color_profiles.get(sb, []),
            )
            dx, dy, rot = relative_pose_for_mating(sa, sb, piece_size)
            if geo >= 1.0:
                reasons = [
                    f"{ea.value} edge of {piece_a.piece_id}.{sa} complements "
                    f"{eb.value} edge of {piece_b.piece_id}.{sb}",
                ]
            else:
                reasons = [
                    f"observed edge types conflict ({ea.value}/{eb.value}) — "
                    "kept as a low-ranked candidate in case of misperception",
                ]
            if color > 0.75:
                reasons.append("strong color continuity across the mating edge")
            elif color < 0.35:
                reasons.append("weak color continuity (visual mismatch)")
            if shape_s > 0.8:
                reasons.append("compatible contour curvature statistics")
            candidates.append(
                MatingCandidate(
                    side_a=sa,
                    side_b=sb,
                    geometric_score=geo,
                    color_score=color,
                    shape_score=shape_s,
                    rotation=rot,
                    dx=dx,
                    dy=dy,
                    reasons=reasons,
                )
            )
    candidates.sort(key=lambda c: c.compatibility, reverse=True)
    return candidates


def best_mating(
    piece_a: Piece, piece_b: Piece, piece_size: float
) -> MatingCandidate | None:
    """Highest-scoring mating of A onto B, or None if nothing is admissible."""
    candidates = score_pair(piece_a, piece_b, piece_size)
    return candidates[0] if candidates else None
