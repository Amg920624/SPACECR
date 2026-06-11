"""Core data schemas for SPARC-R.

Every module in the system communicates through these Pydantic models.
They are the contract between perception, reasoning, planning, memory and
the dashboard, and they are also the JSON wire format for the (optional)
API server.

Geometric conventions (2D MVP, image coordinates, y grows downward):
    - Piece sides are named ``top / right / bottom / left`` in the piece's
      *canonical* (unrotated) frame.
    - Side outward-normal angles in degrees: right=0, bottom=90, left=180,
      top=270.
    - ``orientation`` is the piece's current rotation in degrees relative to
      its canonical frame.
    - A relative pose ``(dx, dy, rotation)`` for a hypothesis "A mates B"
      means: rotate A to absolute orientation ``rotation`` and place its
      centroid at ``B.centroid + (dx, dy)`` (with B normalized to
      orientation 0).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Sides & geometry helpers
# ---------------------------------------------------------------------------

SIDES = ("top", "right", "bottom", "left")

SIDE_NORMAL_ANGLE = {"right": 0.0, "bottom": 90.0, "left": 180.0, "top": 270.0}
SIDE_NORMAL_VEC = {
    "top": (0.0, -1.0),
    "right": (1.0, 0.0),
    "bottom": (0.0, 1.0),
    "left": (-1.0, 0.0),
}
OPPOSITE_SIDE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}


class EdgeType(str, Enum):
    """Geometric type of one side of a piece."""

    TAB = "tab"      # protrusion
    BLANK = "blank"  # indentation
    FLAT = "flat"    # straight border edge


class PieceStatus(str, Enum):
    UNPLACED = "unplaced"
    PLACED = "placed"
    LOCKED = "locked"  # part of a confirmed subassembly


class PieceRole(str, Enum):
    """Symbolic role derived from the number of flat edges."""

    CORNER = "corner"      # 2 flat edges
    BORDER = "border"      # 1 flat edge
    INTERIOR = "interior"  # 0 flat edges
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Piece
# ---------------------------------------------------------------------------


class Piece(BaseModel):
    """A detected (or synthetic) puzzle piece represented as a graph node."""

    piece_id: str
    centroid: tuple[float, float]
    orientation: float = 0.0
    contour: list[tuple[float, float]] = Field(default_factory=list)
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    edge_features: dict[str, EdgeType] = Field(default_factory=dict)
    # Mean RGB colors sampled along each side, used for color-continuity
    # reasoning across mating edges.
    edge_color_profiles: dict[str, list[list[float]]] = Field(default_factory=dict)
    color_embedding: list[float] = Field(default_factory=list)
    shape_embedding: list[float] = Field(default_factory=list)
    visual_embedding: list[float] = Field(default_factory=list)
    status: PieceStatus = PieceStatus.UNPLACED

    @property
    def role(self) -> PieceRole:
        if not self.edge_features:
            return PieceRole.UNKNOWN
        n_flat = sum(1 for e in self.edge_features.values() if e == EdgeType.FLAT)
        if n_flat >= 2:
            return PieceRole.CORNER
        if n_flat == 1:
            return PieceRole.BORDER
        return PieceRole.INTERIOR

    def feature_vector(self) -> list[float]:
        """Concatenated embedding used as the GNN node feature.

        Layout: shape (16) | per-side colors (12) | visual (8) | per-side
        edge types (4, in SIDES order: tab=1, blank=-1, flat=0). The edge
        types come from perception (and may be wrong under noise) — they are
        observations, not ground truth.
        """
        edge_code = {"tab": 1.0, "blank": -1.0, "flat": 0.0}
        edges = [
            edge_code[self.edge_features[s].value] if s in self.edge_features else 0.0
            for s in SIDES
        ]
        return (
            list(self.shape_embedding)
            + list(self.color_embedding)
            + list(self.visual_embedding)
            + edges
        )


# ---------------------------------------------------------------------------
# Hypotheses
# ---------------------------------------------------------------------------


class RelativePose(BaseModel):
    """Pose of piece A relative to piece B in B's normalized frame."""

    dx: float
    dy: float
    rotation: float  # degrees

    def as_list(self) -> list[float]:
        return [self.dx, self.dy, self.rotation]


class ScoreBreakdown(BaseModel):
    """Every term that contributed to a hypothesis ranking score."""

    visual_compatibility: float = 0.0
    shape_compatibility: float = 0.0
    neural_compatibility: float = 0.0  # trained GNN pair score (blend/only modes)
    graph_attention_score: float = 0.0
    symbolic_rule_bonus: float = 0.0
    memory_bonus: float = 0.0
    uncertainty_penalty: float = 0.0
    failed_attempt_penalty: float = 0.0


class Hypothesis(BaseModel):
    """A candidate assembly step: mate ``side_a`` of A with ``side_b`` of B."""

    hypothesis_id: str
    piece_a: str
    piece_b: str
    side_a: str
    side_b: str
    relative_pose: RelativePose
    compatibility_score: float
    uncertainty: float
    reasoning: list[str] = Field(default_factory=list)
    breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    final_score: float = 0.0


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class ActionType(str, Enum):
    SIMULATE_PLACE = "simulate_place"
    PLACE_PIECE = "place_piece"
    PICK_AND_PLACE = "pick_and_place"  # reserved for robot integration


class PlannedAction(BaseModel):
    """An executable action derived from the top-ranked hypothesis."""

    action_type: ActionType = ActionType.SIMULATE_PLACE
    piece_id: str
    target_piece_id: str
    move_to: tuple[float, float]
    rotate_to: float
    hypothesis_id: str
    predicted_relative_pose: RelativePose
    confidence: float
    uncertainty: float


class RobotAction(BaseModel):
    """Extension point for Stage 4+ robot integration (not used in 2D MVP)."""

    action_type: ActionType = ActionType.PICK_AND_PLACE
    grasp_pose: list[float]  # [x, y, z, roll, pitch, yaw]
    place_pose: list[float]
    force_limit: float = 2.0
    retry_strategy: str = "small_rotation_search"


# ---------------------------------------------------------------------------
# Feedback & memory
# ---------------------------------------------------------------------------


class FeedbackOutcome(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    PARTIAL_MATCH = "partial_match"
    PHYSICALLY_IMPOSSIBLE = "physically_impossible"
    VISUALLY_PLAUSIBLE_GEOMETRICALLY_WRONG = "visually_plausible_geometrically_wrong"


class FeedbackRecord(BaseModel):
    """One piece of feedback about an attempted hypothesis."""

    hypothesis_id: str
    piece_a: str
    piece_b: str
    rotation_tested: float
    outcome: FeedbackOutcome
    failure_reason: Optional[str] = None
    previous_confidence: float = 0.0
    updated_confidence: float = 0.0
    source: str = "human"  # "human" | "simulator" | "robot"


class HypothesisMemoryRecord(BaseModel):
    """Persistent record of an attempted (or confirmed) hypothesis."""

    hypothesis_id: str
    piece_a: str
    piece_b: str
    side_a: str
    side_b: str
    rotation_tested: float
    result: FeedbackOutcome
    failure_reason: Optional[str] = None
    previous_confidence: float = 0.0
    updated_confidence: float = 0.0
    attempts: int = 1


# ---------------------------------------------------------------------------
# Top-level system output
# ---------------------------------------------------------------------------


class ReasoningOutput(BaseModel):
    """The full output of one cognitive-loop iteration."""

    next_action: Optional[PlannedAction] = None
    top_hypotheses: list[Hypothesis] = Field(default_factory=list)
    memory_updates: list[HypothesisMemoryRecord] = Field(default_factory=list)
    explanation: str = ""
