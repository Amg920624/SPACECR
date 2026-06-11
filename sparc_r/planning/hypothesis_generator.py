"""Hypothesis generation: the heart of the Assembly Hypothesis Engine.

For every unplaced piece A and every anchor piece B connected to it in the
spatial graph, generate candidate matings (from the compatibility model,
optionally blended with GNN predictions), enrich them with memory penalties
and symbolic-rule bonuses, attach explanations, and rank them.
"""

from __future__ import annotations

import itertools
from typing import Optional

import networkx as nx

from sparc_r.api.schemas import (
    Hypothesis,
    Piece,
    RelativePose,
    ScoreBreakdown,
)
from sparc_r.graph_reasoning.compatibility_model import MatingCandidate, score_pair
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory
from sparc_r.planning.ranking import rank_hypotheses
from sparc_r.planning.symbolic_rules import RuleContext, apply_rules

_id_counter = itertools.count(1)


def _next_hypothesis_id() -> str:
    return f"H_{next(_id_counter):05d}"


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

    # ------------------------------------------------------------------
    def generate(
        self,
        graph: nx.Graph,
        attention_scores: Optional[dict[tuple[str, str], float]] = None,
        gnn_uncertainty: Optional[dict[tuple[str, str], float]] = None,
        candidates_per_pair: int = 2,
    ) -> list[Hypothesis]:
        """Produce ranked hypotheses from the current scene graph.

        ``attention_scores`` / ``gnn_uncertainty`` are optional per-edge
        outputs of the Spatial-GNN keyed by (piece_a, piece_b).
        """
        attention_scores = attention_scores or {}
        gnn_uncertainty = gnn_uncertainty or {}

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
                if self.memory.pair_impossible(pid_a, pid_b):
                    continue  # a past failure ruled this pair out entirely
                piece_b = self.spatial.pieces[pid_b]
                open_b = self.spatial.open_sides(pid_b)
                matings = [
                    m
                    for m in score_pair(piece_a, piece_b, self.piece_size)
                    if m.side_b in open_b
                ][:candidates_per_pair]
                for mating in matings:
                    hyp = self._build_hypothesis(
                        piece_a,
                        piece_b,
                        mating,
                        attention=attention_scores.get((pid_a, pid_b), 0.0),
                        gnn_unc=gnn_uncertainty.get((pid_a, pid_b)),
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
    def _build_hypothesis(
        self,
        piece_a: Piece,
        piece_b: Piece,
        mating: MatingCandidate,
        attention: float,
        gnn_unc: Optional[float],
    ) -> Optional[Hypothesis]:
        mem_cfg = self.cfg["memory"]

        if self.memory.confirmed(piece_a.piece_id, piece_b.piece_id):
            return None  # already joined; nothing to hypothesize

        # Baseline uncertainty: low compatibility => high uncertainty.
        uncertainty = 1.0 - mating.compatibility
        if gnn_unc is not None:
            uncertainty = 0.5 * uncertainty + 0.5 * float(gnn_unc)

        # Memory: penalty per failed attempt at this (pair, rotation), and a
        # hard block once the same attempt has failed too often.
        n_failed = self.memory.failed_attempts(
            piece_a.piece_id, piece_b.piece_id, mating.rotation
        )
        if n_failed >= int(mem_cfg["block_after_failures"]):
            return None
        failed_penalty = min(
            n_failed * float(mem_cfg["failed_attempt_penalty"]),
            float(mem_cfg["max_failed_penalty"]),
        )
        memory_bonus = 0.0
        reasons = list(mating.reasons)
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
            compatibility_score=mating.compatibility,
            uncertainty=round(uncertainty, 4),
            reasoning=reasons,
            breakdown=breakdown,
        )
