"""Action planning: turn the top-ranked hypothesis into an executable action.

Stage 1 produces :class:`PlannedAction` (simulated placement). The
``to_robot_action`` hook shows how the same hypothesis maps to a Stage 4+
pick-and-place command; it is a documented stub, not a tested integration.
"""

from __future__ import annotations

from typing import Optional

from sparc_r.api.schemas import (
    ActionType,
    Hypothesis,
    PlannedAction,
    RobotAction,
)
from sparc_r.memory.spatial_memory import SpatialMemory


class ActionPlanner:
    """Converts hypotheses into actions against the current scene state."""

    def __init__(self, spatial_memory: SpatialMemory) -> None:
        self.spatial = spatial_memory

    def plan(self, hypothesis: Optional[Hypothesis]) -> Optional[PlannedAction]:
        """Plan a simulated placement for the given hypothesis."""
        if hypothesis is None:
            return None
        target = self.spatial.pieces[hypothesis.piece_b]
        pose = hypothesis.relative_pose
        # Target piece is normalized to orientation 0 once placed, so the
        # world-frame goal is a straight offset from its centroid.
        move_to = (target.centroid[0] + pose.dx, target.centroid[1] + pose.dy)
        return PlannedAction(
            action_type=ActionType.SIMULATE_PLACE,
            piece_id=hypothesis.piece_a,
            target_piece_id=hypothesis.piece_b,
            move_to=move_to,
            rotate_to=pose.rotation,
            hypothesis_id=hypothesis.hypothesis_id,
            predicted_relative_pose=pose,
            confidence=hypothesis.compatibility_score,
            uncertainty=hypothesis.uncertainty,
        )

    def to_robot_action(
        self, action: PlannedAction, table_height: float = 0.0
    ) -> RobotAction:
        """Map a 2D placement to a 6D pick-and-place command (Stage 4 stub).

        Assumes a top-down grasp: z from table height, roll/pitch fixed,
        yaw from the 2D rotation. Real integration must add grasp synthesis,
        collision checking and force control.
        """
        piece = self.spatial.pieces[action.piece_id]
        return RobotAction(
            action_type=ActionType.PICK_AND_PLACE,
            grasp_pose=[
                piece.centroid[0],
                piece.centroid[1],
                table_height,
                0.0,
                180.0,  # gripper pointing down
                piece.orientation,
            ],
            place_pose=[
                action.move_to[0],
                action.move_to[1],
                table_height,
                0.0,
                180.0,
                action.rotate_to,
            ],
            force_limit=2.0,
            retry_strategy="small_rotation_search",
        )
