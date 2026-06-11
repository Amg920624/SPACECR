"""End-to-end test of the full cognitive loop.

Generate puzzle scene → encode pieces → build graph → generate hypotheses
→ choose action → apply feedback → update memory → … until solved.
"""

import pytest

from sparc_r.api.schemas import FeedbackOutcome
from sparc_r.config import load_config
from sparc_r.pipeline import SparcPipeline


@pytest.fixture
def pipeline():
    cfg = load_config(
        overrides={
            "puzzle": {"rows": 3, "cols": 3, "seed": 13},
            "simulation": {"max_steps": 120},
        }
    )
    return SparcPipeline(cfg)


class TestEndToEnd:
    def test_full_loop_solves_puzzle(self, pipeline):
        results = pipeline.run()
        assert pipeline.environment.solved, (
            f"placed {len(pipeline.environment.placed)}/9 in {len(results)} steps"
        )
        successes = [r for r in results if r.outcome == FeedbackOutcome.SUCCESS]
        assert len(successes) == 8  # 9 pieces, 1 anchor seeded

    def test_memory_grows_and_no_repeated_failures(self, pipeline):
        results = pipeline.run()
        # Every step produced a memory update.
        assert all(r.memory_record is not None for r in results)
        # The exact same (pair, rotation) is never attempted twice: memory
        # penalties must push failed hypotheses out of the top slot.
        attempted = [
            (
                tuple(sorted((r.memory_record.piece_a, r.memory_record.piece_b))),
                round(r.memory_record.rotation_tested / 90) % 4,
            )
            for r in results
        ]
        assert len(attempted) == len(set(attempted)), "repeated an attempt"

    def test_reasoning_output_schema(self, pipeline):
        output = pipeline.reason()
        assert output.next_action is not None
        assert output.top_hypotheses
        top = output.top_hypotheses[0]
        assert output.next_action.piece_id == top.piece_a
        assert 0.0 <= top.compatibility_score <= 1.0
        assert 0.0 <= top.uncertainty <= 1.0
        assert top.reasoning
        assert output.explanation
        # Round-trips through JSON (the API wire format).
        as_json = output.model_dump_json()
        assert top.hypothesis_id in as_json

    def test_human_feedback_path(self, pipeline):
        output = pipeline.reason()
        top = output.top_hypotheses[0]
        record = pipeline.apply_feedback(
            top, FeedbackOutcome.FAILED, failure_reason="human_rejected",
            source="human",
        )
        assert record.result == FeedbackOutcome.FAILED
        events = pipeline.feedback_store.all_events()
        assert events[-1].source == "human"
        # The rejected hypothesis is no longer the top recommendation.
        new_top = pipeline.reason().top_hypotheses[0]
        assert (new_top.piece_a, new_top.piece_b, new_top.relative_pose.rotation) != (
            top.piece_a, top.piece_b, top.relative_pose.rotation,
        )

    def test_gnn_blended_pipeline_runs(self):
        pytest.importorskip("torch")
        cfg = load_config(
            overrides={
                "puzzle": {"rows": 2, "cols": 2, "seed": 3},
                "gnn": {"enabled": True},
                "simulation": {"max_steps": 30},
            }
        )
        pipe = SparcPipeline(cfg)
        assert pipe.gnn is not None
        output = pipe.reason()
        assert output.top_hypotheses
        # Untrained GNN must not break the loop; baseline still drives it.
        pipe.run()
        assert len(pipe.environment.placed) >= 2
