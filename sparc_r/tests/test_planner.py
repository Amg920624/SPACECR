"""Tests: symbolic rules, ranking, hypothesis generation, action planning,
feedback processing."""

import pytest

from sparc_r.api.schemas import (
    ActionType,
    FeedbackOutcome,
    Hypothesis,
    RelativePose,
    ScoreBreakdown,
)
from sparc_r.config import load_config
from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.feedback.feedback_processor import FeedbackProcessor
from sparc_r.graph_reasoning.graph_builder import build_graph
from sparc_r.memory.feedback_store import FeedbackStore
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory
from sparc_r.planning.action_planner import ActionPlanner
from sparc_r.planning.hypothesis_generator import HypothesisGenerator
from sparc_r.planning.ranking import compute_final_score, rank_hypotheses
from sparc_r.simulation.puzzle_generator import generate_puzzle


@pytest.fixture
def world():
    cfg = load_config()
    scene = generate_puzzle(rows=3, cols=3, piece_size=60, seed=11)
    encode_pieces(scene.pieces, piece_images=scene.piece_images)
    spatial = SpatialMemory(scene.pieces)
    memory = HypothesisMemory()
    store = FeedbackStore()
    generator = HypothesisGenerator(cfg, memory, spatial, piece_size=60.0)
    processor = FeedbackProcessor(memory, spatial, store, cfg)
    graph = build_graph(scene.pieces, topology="fully_connected")
    return cfg, scene, spatial, memory, store, generator, processor, graph


def make_hypothesis(score_kw=None, **kw):
    defaults = dict(
        hypothesis_id="H_1",
        piece_a="P_001",
        piece_b="P_000",
        side_a="left",
        side_b="right",
        relative_pose=RelativePose(dx=60, dy=0, rotation=0),
        compatibility_score=0.8,
        uncertainty=0.2,
    )
    defaults.update(kw)
    h = Hypothesis(**defaults)
    h.breakdown = ScoreBreakdown(**(score_kw or {}))
    return h


class TestRanking:
    def test_formula(self):
        weights = dict(
            visual=1, shape=1, attention=1, symbolic=1, memory=1,
            uncertainty=1, failed=1,
        )
        b = ScoreBreakdown(
            visual_compatibility=0.5,
            shape_compatibility=0.4,
            graph_attention_score=0.3,
            symbolic_rule_bonus=0.2,
            memory_bonus=0.1,
            uncertainty_penalty=0.3,
            failed_attempt_penalty=0.6,
        )
        assert compute_final_score(b, weights) == pytest.approx(0.6)

    def test_rank_orders_and_filters(self):
        weights = dict(
            visual=1, shape=0, attention=0, symbolic=0, memory=0,
            uncertainty=0, failed=0,
        )
        hyps = [
            make_hypothesis(score_kw={"visual_compatibility": v}, hypothesis_id=f"H_{v}")
            for v in (0.2, 0.9, 0.5)
        ]
        ranked = rank_hypotheses(hyps, weights, top_k=2, min_score=0.3)
        assert [h.breakdown.visual_compatibility for h in ranked] == [0.9, 0.5]


class TestHypothesisGenerator:
    def test_generates_ranked_hypotheses(self, world):
        _, scene, spatial, _, _, generator, _, graph = world
        anchor = scene.pieces[0].piece_id
        spatial.pieces[anchor].status = "placed"
        hyps = generator.generate(graph)
        assert hyps
        assert all(h.piece_b == anchor for h in hyps)
        scores = [h.final_score for h in hyps]
        assert scores == sorted(scores, reverse=True)
        assert all(h.reasoning for h in hyps)

    def test_failed_attempts_are_penalized(self, world):
        _, scene, spatial, _, _, generator, processor, graph = world
        anchor = scene.pieces[0].piece_id
        spatial.pieces[anchor].status = "placed"
        first = generator.generate(graph)[0]
        score_before = first.final_score

        processor.process(first, FeedbackOutcome.FAILED, "pieces_not_adjacent")
        hyps_after = generator.generate(graph)
        same = [
            h
            for h in hyps_after
            if (h.piece_a, h.piece_b, h.relative_pose.rotation)
            == (first.piece_a, first.piece_b, first.relative_pose.rotation)
        ]
        # Either it dropped out of the top-k entirely or its score dropped.
        assert not same or same[0].final_score < score_before
        # And it must no longer be the #1 recommendation.
        top = hyps_after[0]
        assert (top.piece_a, top.piece_b, top.relative_pose.rotation) != (
            first.piece_a, first.piece_b, first.relative_pose.rotation,
        )

    def test_occupied_sides_excluded(self, world):
        _, scene, spatial, _, _, generator, _, graph = world
        anchor = scene.pieces[0].piece_id
        spatial.pieces[anchor].status = "placed"
        for side in spatial.pieces[anchor].edge_features:
            spatial.occupy_side(anchor, side)
        assert generator.generate(graph) == []


class TestActionPlanner:
    def test_plan_from_hypothesis(self, world):
        _, scene, spatial, *_ = world
        planner = ActionPlanner(spatial)
        target = scene.pieces[0]
        hyp = make_hypothesis(piece_b=target.piece_id)
        action = planner.plan(hyp)
        assert action.action_type == ActionType.SIMULATE_PLACE
        assert action.move_to == (target.centroid[0] + 60, target.centroid[1])
        assert action.rotate_to == 0
        assert planner.plan(None) is None

    def test_robot_action_stub(self, world):
        _, scene, spatial, *_ = world
        planner = ActionPlanner(spatial)
        hyp = make_hypothesis(
            piece_a=scene.pieces[1].piece_id, piece_b=scene.pieces[0].piece_id
        )
        robot = planner.to_robot_action(planner.plan(hyp))
        assert len(robot.grasp_pose) == 6 and len(robot.place_pose) == 6
        assert robot.action_type == ActionType.PICK_AND_PLACE


class TestFeedbackProcessor:
    def test_success_updates_all_memories(self, world):
        _, _, spatial, memory, store, _, processor, _ = world
        hyp = make_hypothesis()
        rec = processor.process(hyp, FeedbackOutcome.SUCCESS)
        assert rec.updated_confidence >= 0.95
        assert memory.confirmed("P_001", "P_000")
        assert spatial.same_subassembly("P_001", "P_000")
        assert "left" not in spatial.open_sides("P_001")
        assert len(store.all_events()) == 1

    def test_failure_decays_confidence(self, world):
        cfg, _, _, memory, _, _, processor, _ = world
        hyp = make_hypothesis(compatibility_score=0.76)
        rec = processor.process(hyp, FeedbackOutcome.FAILED, "edge mismatch")
        decay = float(cfg["memory"]["confidence_decay_on_failure"])
        assert rec.updated_confidence == pytest.approx(0.76 * decay)
        assert rec.failure_reason == "edge mismatch"
        assert memory.failed_attempts("P_001", "P_000", 0.0) == 1
