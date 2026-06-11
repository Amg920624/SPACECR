"""Action simulator: executes planned actions against the puzzle environment.

In Stage 1 "acting" means asking the environment to verify the placement and,
on success, snapping the piece into place. The interface deliberately mirrors
what a robot executor would expose (execute → result), so Stage 4 can swap in
a real arm without touching the planner.
"""

from __future__ import annotations

from sparc_r.api.schemas import Hypothesis, PlannedAction
from sparc_r.simulation.puzzle_environment import PlacementResult, PuzzleEnvironment


class ActionSimulator:
    """Executes :class:`PlannedAction` objects in the 2D simulation."""

    def __init__(self, environment: PuzzleEnvironment) -> None:
        self.environment = environment

    def execute(self, action: PlannedAction, hypothesis: Hypothesis) -> PlacementResult:
        """Attempt the placement described by ``action`` / ``hypothesis``."""
        result = self.environment.verify_placement(
            piece_a=hypothesis.piece_a,
            piece_b=hypothesis.piece_b,
            side_a=hypothesis.side_a,
            side_b=hypothesis.side_b,
            rotation=hypothesis.relative_pose.rotation,
        )
        if result.success:
            self.environment.apply_success(hypothesis.piece_a)
        return result
