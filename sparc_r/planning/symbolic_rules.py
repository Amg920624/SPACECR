"""Symbolic assembly rules.

Each rule inspects a candidate hypothesis in context (spatial memory, piece
roles, uncertainty) and returns a score adjustment plus a human-readable
reason. Rules encode assembly know-how that should not have to be learned
from data: corners first, borders before interior, don't repeat failures,
prefer confident moves, grow confirmed subassemblies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sparc_r.api.schemas import Piece, PieceRole
from sparc_r.memory.spatial_memory import SpatialMemory


@dataclass
class RuleResult:
    bonus: float
    reason: str | None  # None when the rule did not fire


@dataclass
class RuleContext:
    """Everything a rule may consult."""

    piece_a: Piece          # the piece being placed
    piece_b: Piece          # the anchor piece
    uncertainty: float
    color_score: float
    spatial_memory: SpatialMemory
    cfg: dict               # symbolic_rules config section


def rule_corners_first(ctx: RuleContext) -> RuleResult:
    if ctx.piece_a.role == PieceRole.CORNER:
        return RuleResult(float(ctx.cfg["corner_bonus"]), "corner piece prioritized (corners-first)")
    return RuleResult(0.0, None)


def rule_borders_before_interior(ctx: RuleContext) -> RuleResult:
    if ctx.piece_a.role == PieceRole.BORDER:
        return RuleResult(float(ctx.cfg["border_bonus"]), "border piece prioritized over interior")
    return RuleResult(0.0, None)


def rule_low_uncertainty(ctx: RuleContext) -> RuleResult:
    if ctx.uncertainty < float(ctx.cfg["uncertainty_threshold"]):
        return RuleResult(float(ctx.cfg["low_uncertainty_bonus"]), "low-uncertainty action prioritized")
    return RuleResult(0.0, None)


def rule_grow_subassembly(ctx: RuleContext) -> RuleResult:
    size = ctx.spatial_memory.subassembly_size(ctx.piece_b.piece_id)
    if size > 1:
        return RuleResult(
            float(ctx.cfg["subassembly_bonus"]),
            f"extends confirmed subassembly of {size} pieces",
        )
    return RuleResult(0.0, None)


def rule_color_continuity(ctx: RuleContext) -> RuleResult:
    if ctx.color_score > 0.75:
        return RuleResult(
            float(ctx.cfg["color_continuity_bonus"]),
            "visually continuous region preferred",
        )
    return RuleResult(0.0, None)


DEFAULT_RULES: list[Callable[[RuleContext], RuleResult]] = [
    rule_corners_first,
    rule_borders_before_interior,
    rule_low_uncertainty,
    rule_grow_subassembly,
    rule_color_continuity,
]


def apply_rules(
    ctx: RuleContext, rules: list[Callable[[RuleContext], RuleResult]] | None = None
) -> tuple[float, list[str]]:
    """Run all rules; return (total bonus, list of fired reasons)."""
    total = 0.0
    reasons: list[str] = []
    for rule in rules or DEFAULT_RULES:
        result = rule(ctx)
        if result.reason is not None:
            total += result.bonus
            reasons.append(result.reason)
    return total, reasons
