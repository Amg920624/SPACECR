"""Puzzle environment: the ground-truth oracle for the 2D simulation.

The environment owns the hidden solution and verifies attempted placements.
It plays the role that physics + a human verifier would play in a real
assembly cell: the reasoning pipeline proposes, the environment disposes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sparc_r.api.schemas import FeedbackOutcome, PieceStatus
from sparc_r.simulation.puzzle_generator import PuzzleScene, true_relative_pose


@dataclass
class PlacementResult:
    """Outcome of verifying one attempted placement."""

    outcome: FeedbackOutcome
    failure_reason: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.outcome == FeedbackOutcome.SUCCESS


class PuzzleEnvironment:
    """Verifies hypotheses against the hidden ground truth and tracks state."""

    def __init__(self, scene: PuzzleScene, snap_tolerance: float = 10.0) -> None:
        self.scene = scene
        self.snap_tolerance = snap_tolerance
        self.placed: set[str] = set()

    # ------------------------------------------------------------------
    def seed_first_piece(self, piece_id: Optional[str] = None) -> str:
        """Place an initial anchor piece (a corner by default)."""
        if piece_id is None:
            corners = [
                p.piece_id for p in self.scene.pieces if p.role.value == "corner"
            ]
            piece_id = corners[0] if corners else self.scene.pieces[0].piece_id
        self._mark_placed(piece_id)
        return piece_id

    def _mark_placed(self, piece_id: str) -> None:
        self.placed.add(piece_id)
        piece = self.scene.piece_by_id(piece_id)
        r, c = self.scene.grid_positions[piece_id]
        s = self.scene.piece_size
        piece.centroid = ((c + 0.5) * s, (r + 0.5) * s)
        piece.orientation = 0.0
        piece.status = PieceStatus.PLACED

    # ------------------------------------------------------------------
    def verify_placement(
        self,
        piece_a: str,
        piece_b: str,
        side_a: str,
        side_b: str,
        rotation: float,
    ) -> PlacementResult:
        """Check whether mating ``side_a`` of A to ``side_b`` of B is correct.

        Distinguishes failure modes so the memory module can learn *why*
        an attempt failed, not just that it failed.
        """
        if piece_a in self.placed:
            return PlacementResult(FeedbackOutcome.FAILED, "piece_already_placed")
        if piece_b not in self.placed:
            return PlacementResult(FeedbackOutcome.FAILED, "target_not_placed")

        truth = true_relative_pose(self.scene, piece_a, piece_b)
        if truth is None:
            return PlacementResult(FeedbackOutcome.FAILED, "pieces_not_adjacent")

        true_side_a, true_side_b, _, _, true_rot = truth
        if side_b != true_side_b:
            return PlacementResult(FeedbackOutcome.FAILED, "wrong_side_of_target")
        if side_a != true_side_a:
            # Right neighbor and side of B, but the piece is oriented so the
            # wrong edge of A would mate: geometrically wrong even though the
            # neighborhood is visually plausible.
            return PlacementResult(
                FeedbackOutcome.VISUALLY_PLAUSIBLE_GEOMETRICALLY_WRONG,
                "edge_mismatch",
            )
        if abs((rotation - true_rot + 180.0) % 360.0 - 180.0) > 5.0:
            return PlacementResult(FeedbackOutcome.FAILED, "wrong_rotation")

        return PlacementResult(FeedbackOutcome.SUCCESS)

    def apply_success(self, piece_a: str) -> None:
        """Snap a verified piece into its solved pose."""
        self._mark_placed(piece_a)

    @property
    def solved(self) -> bool:
        return len(self.placed) == len(self.scene.pieces)
