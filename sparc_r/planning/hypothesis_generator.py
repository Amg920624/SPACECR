"""Hypothesis generation: the heart of the Assembly Hypothesis Engine.

For every unplaced piece A and every anchor piece B, generate candidate
matings, enrich them with memory penalties and symbolic-rule bonuses, attach
explanations, and rank them.

Three scoring modes (``cfg.gnn.enabled`` / ``cfg.gnn.mode``):

* **baseline** — deterministic compatibility model only;
* **blend** — baseline matings, with the GNN's pair compatibility and
  uncertainty mixed in (weight ``cfg.gnn.blend_weight``);
* **only** — the GNN's pair predictions drive scoring and pose: the predicted
  (dx, dy, rotation) is snapped to the nearest discrete side mating.

Memory and symbolic rules can each be disabled via ``cfg.memory.enabled`` /
``cfg.symbolic_rules.enabled`` for ablation studies.
"""

from __future__ import annotations

import itertools
import math
from typing import Optional

import networkx as nx

from sparc_r.api.schemas import (
    SIDE_NORMAL_ANGLE,
    Hypothesis,
    Piece,
    RelativePose,
    ScoreBreakdown,
)
from sparc_r.graph_reasoning.compatibility_model import (
    MatingCandidate,
    relative_pose_for_mating,
    score_pair,
)
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory
from sparc_r.planning.ranking import rank_hypotheses
from sparc_r.planning.symbolic_rules import RuleContext, apply_rules

_id_counter = itertools.count(1)

_ANGLE_TO_SIDE = {v: k for k, v in SIDE_NORMAL_ANGLE.items()}


def _next_hypothesis_id() -> str:
    return f"H_{next(_id_counter):05d}"


def snap_pose_to_mating(
    dx: float, dy: float, rotation: float, piece_size: float
) -> tuple[str, str, float, float, float]:
    """Snap a continuous predicted pose to the nearest discrete side mating.

    Returns (side_a, side_b, dx, dy, rotation) with the offset on B's side
    normal and rotation a multiple of 90 degrees.
    """
    angle_b = math.degrees(math.atan2(dy, dx)) % 360.0
    side_b_angle = (round(angle_b / 90.0) % 4) * 90.0
    side_b = _ANGLE_TO_SIDE[side_b_angle]
    rot = (round(rotation / 90.0) % 4) * 90.0
    side_a_angle = (side_b_angle + 180.0 - rot) % 360.0
    side_a = _ANGLE_TO_SIDE[side_a_angle]
    sdx, sdy, srot = relative_pose_for_mating(side_a, side_b, piece_size)
    return side_a, side_b, sdx, sdy, srot


class HypothesisGenerator:
    """Generates ranked assembly hypotheses for one reasoning step."""

    def __init__(
        self,
        cfg: dict,
        hypothesis_memory: HypothesisMemory,
        spatial_memory: SpatialMemory,
        piece_size: float,
    ) -> None:
        self.cfg = cfg
        self.memory = hypothesis_memory
        self.spatial = spatial_memory
        self.piece_size = piece_size

    # -- ablation switches -------------------------------------------------
    @property
    def memory_enabled(self) -> bool:
        return bool(self.cfg["memory"].get("enabled", True))

    @property
    def rules_enabled(self) -> bool:
        return bool(self.cfg["symbolic_rules"].get("enabled", True))

    @property
    def scoring_mode(self) -> str:
        if not bool(self.cfg["gnn"].get("enabled", False)):
            return "baseline"
        return str(self.cfg["gnn"].get("mode", "blend"))

    # ------------------------------------------------------------------
    def generate(
        self,
        graph: nx.Graph,
        attention_scores: Optional[dict[tuple[str, str], float]] = None,
        gnn_predictions: Optional[dict[tuple[str, str], dict]] = None,
        candidates_per_pair: int = 2,
    ) -> list[Hypothesis]:
        """Produce ranked hypotheses from the current scene graph.

        ``gnn_predictions`` maps ordered (piece_a, piece_b) pairs to the
        Spatial-GNN's ``{compatibility, pose, uncertainty}`` outputs.
        """
        attention_scores = attention_scores or {}
        gnn_predictions = gnn_predictions or {}

        placed = self.spatial.placed_ids()
        unplaced = self.spatial.unplaced_ids()
        # Anchors: placed pieces if any exist; otherwise reason over all
        # pieces (cold start, e.g. choosing the very first join).
        anchors = placed if placed else set(self.spatial.pieces)

        hypotheses: list[Hypothesis] = []
        for pid_a in sorted(unplaced):
            piece_a = self.spatial.pieces[pid_a]
            # Every placed anchor is a candidate target: scatter-space graph
            # proximity says nothing about assembly adjacency, so the graph
            # informs GNN reasoning/attention rather than gating candidates.
            for pid_b in sorted(anchors):
                if pid_b == pid_a:
                    continue
                if self.memory_enabled and self.memory.pair_impossible(pid_a, pid_b):
                    continue  # a past failure ruled this pair out entirely
                piece_b = self.spatial.pieces[pid_b]
                gnn_pred = gnn_predictions.get((pid_a, pid_b))
                for mating in self._matings(piece_a, piece_b, gnn_pred, candidates_per_pair):
                    hyp = self._build_hypothesis(
                        piece_a,
                        piece_b,
                        mating,
                        attention=attention_scores.get((pid_a, pid_b), 0.0),
                        gnn_pred=gnn_pred,
                    )
                    if hyp is not None:
                        hypotheses.append(hyp)

        weights = self.cfg["ranking"]["weights"]
        return rank_hypotheses(
            hypotheses,
            weights,
            top_k=int(self.cfg["ranking"]["top_k"]),
            min_score=float(self.cfg["ranking"]["min_score"]),
        )

    # ------------------------------------------------------------------
    def _matings(
        self,
        piece_a: Piece,
        piece_b: Piece,
        gnn_pred: Optional[dict],
        candidates_per_pair: int,
    ) -> list[MatingCandidate]:
        """Candidate matings for one pair, according to the scoring mode."""
        open_b = self.spatial.open_sides(piece_b.piece_id)

        if self.scoring_mode == "only" and gnn_pred is not None:
            dx, dy, rot = gnn_pred["pose"]
            side_a, side_b, sdx, sdy, srot = snap_pose_to_mating(
                dx, dy, rot, self.piece_size
            )
            if side_b not in open_b:
                return []
            score = float(gnn_pred["compatibility"])
            return [
                MatingCandidate(
                    side_a=side_a,
                    side_b=side_b,
                    geometric_score=score,
                    color_score=score,
                    shape_score=score,
                    rotation=srot,
                    dx=sdx,
                    dy=sdy,
                    reasons=[
                        f"GNN pair compatibility {score:.2f}",
                        f"GNN pose snapped to {side_a}->{side_b} mating",
                    ],
                )
            ]

        return [
            m
            for m in score_pair(piece_a, piece_b, self.piece_size)
            if m.side_b in open_b
        ][:candidates_per_pair]

    # ------------------------------------------------------------------
    def _build_hypothesis(
        self,
        piece_a: Piece,
        piece_b: Piece,
        mating: MatingCandidate,
        attention: float,
        gnn_pred: Optional[dict],
    ) -> Optional[Hypothesis]:
        mem_cfg = self.cfg["memory"]
        mode = self.scoring_mode

        if self.memory_enabled and self.memory.confirmed(
            piece_a.piece_id, piece_b.piece_id
        ):
            return None  # already joined; nothing to hypothesize

        compatibility = mating.compatibility
        # Baseline uncertainty: low compatibility => high uncertainty.
        uncertainty = 1.0 - compatibility
        neural_compat = 0.0
        reasons = list(mating.reasons)

        if gnn_pred is not None and mode == "blend":
            w = float(self.cfg["gnn"].get("blend_weight", 0.3))
            neural_compat = float(gnn_pred["compatibility"])
            compatibility = (1 - w) * compatibility + w * neural_compat
            uncertainty = (1 - w) * uncertainty + w * float(gnn_pred["uncertainty"])
            reasons.append(
                f"GNN pair score {neural_compat:.2f} blended (w={w})"
            )
        elif gnn_pred is not None and mode == "only":
            neural_compat = float(gnn_pred["compatibility"])
            uncertainty = float(gnn_pred["uncertainty"])

        # Memory: penalty per failed attempt at this (pair, rotation), and a
        # hard block once the same attempt has failed too often.
        failed_penalty = 0.0
        memory_bonus = 0.0
        if self.memory_enabled:
            n_failed = self.memory.failed_attempts(
                piece_a.piece_id, piece_b.piece_id, mating.rotation
            )
            if n_failed >= int(mem_cfg["block_after_failures"]):
                return None
            failed_penalty = min(
                n_failed * float(mem_cfg["failed_attempt_penalty"]),
                float(mem_cfg["max_failed_penalty"]),
            )
            if n_failed:
                rec = self.memory.lookup(
                    piece_a.piece_id, piece_b.piece_id, mating.rotation
                )
                reasons.append(
                    f"previously failed {n_failed}x at this rotation"
                    + (f" ({rec.failure_reason})" if rec and rec.failure_reason else "")
                )
            elif not self.memory.any_failure(piece_a.piece_id, piece_b.piece_id):
                reasons.append("no previous failed attempt")
        if attention > 0.0:
            reasons.append("high graph attention score")

        rule_bonus = 0.0
        if self.rules_enabled:
            rule_ctx = RuleContext(
                piece_a=piece_a,
                piece_b=piece_b,
                uncertainty=uncertainty,
                color_score=mating.color_score,
                spatial_memory=self.spatial,
                cfg=self.cfg["symbolic_rules"],
            )
            rule_bonus, rule_reasons = apply_rules(rule_ctx)
            reasons.extend(rule_reasons)

        breakdown = ScoreBreakdown(
            visual_compatibility=mating.color_score,
            shape_compatibility=mating.geometric_score * 0.7
            + mating.shape_score * 0.3,
            neural_compatibility=neural_compat,
            graph_attention_score=attention,
            symbolic_rule_bonus=rule_bonus,
            memory_bonus=memory_bonus,
            uncertainty_penalty=uncertainty,
            failed_attempt_penalty=failed_penalty,
        )

        return Hypothesis(
            hypothesis_id=_next_hypothesis_id(),
            piece_a=piece_a.piece_id,
            piece_b=piece_b.piece_id,
            side_a=mating.side_a,
            side_b=mating.side_b,
            relative_pose=RelativePose(
                dx=mating.dx, dy=mating.dy, rotation=mating.rotation
            ),
            compatibility_score=round(compatibility, 4),
            uncertainty=round(uncertainty, 4),
            reasoning=reasons,
            breakdown=breakdown,
        )
