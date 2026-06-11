"""Feedback processing: turn outcomes into memory and belief updates.

Feedback may come from the simulator, a human (dashboard buttons) or — in
later stages — robot force/vision sensing. Each event:

1. is appended to the immutable :class:`FeedbackStore` log;
2. updates the :class:`HypothesisMemory` belief for the (pair, rotation),
   decaying confidence on failure and pinning it high on success;
3. updates :class:`SpatialMemory` (confirmed joins, occupied sides).
"""

from __future__ import annotations

from typing import Optional

from sparc_r.api.schemas import (
    FeedbackOutcome,
    FeedbackRecord,
    Hypothesis,
    HypothesisMemoryRecord,
)
from sparc_r.memory.feedback_store import FeedbackStore
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory


class FeedbackProcessor:
    """Routes feedback events into all memory subsystems."""

    def __init__(
        self,
        hypothesis_memory: HypothesisMemory,
        spatial_memory: SpatialMemory,
        feedback_store: FeedbackStore,
        cfg: dict,
    ) -> None:
        self.memory = hypothesis_memory
        self.spatial = spatial_memory
        self.store = feedback_store
        self.cfg = cfg

    def process(
        self,
        hypothesis: Hypothesis,
        outcome: FeedbackOutcome,
        failure_reason: Optional[str] = None,
        source: str = "simulator",
    ) -> HypothesisMemoryRecord:
        """Apply one feedback event and return the resulting memory record."""
        prev_conf = hypothesis.compatibility_score
        updated_conf = self._updated_confidence(prev_conf, outcome)

        event = FeedbackRecord(
            hypothesis_id=hypothesis.hypothesis_id,
            piece_a=hypothesis.piece_a,
            piece_b=hypothesis.piece_b,
            rotation_tested=hypothesis.relative_pose.rotation,
            outcome=outcome,
            failure_reason=failure_reason,
            previous_confidence=prev_conf,
            updated_confidence=updated_conf,
            source=source,
        )
        self.store.add(event)

        record = HypothesisMemoryRecord(
            hypothesis_id=hypothesis.hypothesis_id,
            piece_a=hypothesis.piece_a,
            piece_b=hypothesis.piece_b,
            side_a=hypothesis.side_a,
            side_b=hypothesis.side_b,
            rotation_tested=hypothesis.relative_pose.rotation,
            result=outcome,
            failure_reason=failure_reason,
            previous_confidence=prev_conf,
            updated_confidence=updated_conf,
        )
        self.memory.record(record)

        if outcome == FeedbackOutcome.SUCCESS:
            self.spatial.confirm_match(hypothesis.piece_a, hypothesis.piece_b)
            self.spatial.occupy_side(hypothesis.piece_a, hypothesis.side_a)
            self.spatial.occupy_side(hypothesis.piece_b, hypothesis.side_b)

        return record

    def _updated_confidence(self, prev: float, outcome: FeedbackOutcome) -> float:
        decay = float(self.cfg["memory"]["confidence_decay_on_failure"])
        if outcome == FeedbackOutcome.SUCCESS:
            return max(prev, 0.95)
        if outcome == FeedbackOutcome.PARTIAL_MATCH:
            return prev * 0.8
        if outcome == FeedbackOutcome.UNCERTAIN:
            return prev * 0.95
        # failed / physically impossible / visually plausible but wrong
        return round(prev * decay, 4)
