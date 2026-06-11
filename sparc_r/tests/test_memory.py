"""Tests: hypothesis memory, spatial memory, feedback store, calibration."""

import pytest

from sparc_r.api.schemas import (
    FeedbackOutcome,
    FeedbackRecord,
    HypothesisMemoryRecord,
)
from sparc_r.feedback.learning_update import ConfidenceCalibrator
from sparc_r.memory.feedback_store import FeedbackStore
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory
from sparc_r.simulation.puzzle_generator import generate_puzzle


def make_record(result=FeedbackOutcome.FAILED, rotation=90.0, **kw):
    defaults = dict(
        hypothesis_id="H_00001",
        piece_a="P_014",
        piece_b="P_032",
        side_a="right",
        side_b="left",
        rotation_tested=rotation,
        result=result,
        failure_reason="edge mismatch" if result == FeedbackOutcome.FAILED else None,
        previous_confidence=0.76,
        updated_confidence=0.18,
    )
    defaults.update(kw)
    return HypothesisMemoryRecord(**defaults)


class TestHypothesisMemory:
    def test_record_and_lookup(self):
        mem = HypothesisMemory()
        mem.record(make_record())
        rec = mem.lookup("P_014", "P_032", 90.0)
        assert rec is not None and rec.failure_reason == "edge mismatch"
        # symmetric: order of pieces must not matter
        assert mem.lookup("P_032", "P_014", 90.0) is not None
        # rotation bucketing: 92 degrees hits the 90 bucket
        assert mem.lookup("P_014", "P_032", 92.0) is not None
        assert mem.lookup("P_014", "P_032", 180.0) is None

    def test_failed_attempts_accumulate(self):
        mem = HypothesisMemory()
        mem.record(make_record())
        mem.record(make_record())
        assert mem.failed_attempts("P_014", "P_032", 90.0) == 2
        assert mem.failed_attempts("P_014", "P_032", 0.0) == 0

    def test_any_failure_and_confirmed(self):
        mem = HypothesisMemory()
        mem.record(make_record(rotation=90.0))
        mem.record(make_record(result=FeedbackOutcome.SUCCESS, rotation=0.0))
        assert mem.any_failure("P_014", "P_032")
        assert mem.confirmed("P_014", "P_032")
        assert not mem.any_failure("P_001", "P_002")

    def test_persistence_roundtrip(self, tmp_path):
        path = tmp_path / "mem.json"
        mem = HypothesisMemory(persist_path=path)
        mem.record(make_record())
        reloaded = HypothesisMemory(persist_path=path)
        assert reloaded.failed_attempts("P_014", "P_032", 90.0) == 1


class TestSpatialMemory:
    @pytest.fixture
    def spatial(self):
        scene = generate_puzzle(rows=2, cols=3, piece_size=60, seed=9)
        return SpatialMemory(scene.pieces)

    def test_subassembly_union(self, spatial):
        ids = sorted(spatial.pieces)
        spatial.confirm_match(ids[0], ids[1])
        spatial.confirm_match(ids[1], ids[2])
        assert spatial.same_subassembly(ids[0], ids[2])
        assert spatial.subassembly_size(ids[0]) == 3
        assert not spatial.same_subassembly(ids[0], ids[3])
        assert spatial.subassemblies() == [set(ids[:3])]

    def test_status_tracking(self, spatial):
        ids = sorted(spatial.pieces)
        assert spatial.placed_ids() == set()
        spatial.confirm_match(ids[0], ids[1])
        assert spatial.placed_ids() == {ids[0], ids[1]}
        assert ids[2] in spatial.unplaced_ids()

    def test_side_occupancy(self, spatial):
        pid = sorted(spatial.pieces)[0]
        assert len(spatial.open_sides(pid)) == 4
        spatial.occupy_side(pid, "right")
        assert "right" not in spatial.open_sides(pid)


class TestFeedbackStore:
    def _event(self, outcome, conf):
        return FeedbackRecord(
            hypothesis_id="H_1",
            piece_a="A",
            piece_b="B",
            rotation_tested=0.0,
            outcome=outcome,
            previous_confidence=conf,
            updated_confidence=conf,
        )

    def test_counts_and_stats(self):
        store = FeedbackStore()
        store.add(self._event(FeedbackOutcome.SUCCESS, 0.9))
        store.add(self._event(FeedbackOutcome.SUCCESS, 0.8))
        store.add(self._event(FeedbackOutcome.FAILED, 0.4))
        assert store.outcome_counts() == {"success": 2, "failed": 1}
        stats = store.calibration_stats()
        assert stats["mean_confidence_on_success"] == pytest.approx(0.85)
        assert stats["mean_confidence_on_failure"] == pytest.approx(0.4)

    def test_persistence(self, tmp_path):
        path = tmp_path / "fb.json"
        store = FeedbackStore(persist_path=path)
        store.add(self._event(FeedbackOutcome.SUCCESS, 0.9))
        reloaded = FeedbackStore(persist_path=path)
        assert len(reloaded.all_events()) == 1


class TestCalibrator:
    def test_no_fit_with_few_events(self):
        store = FeedbackStore()
        cal = ConfidenceCalibrator(min_events=5)
        cal.fit(store)
        assert not cal.fitted
        assert cal.apply(0.7) == pytest.approx(0.7)

    def test_overconfident_system_gets_compressed(self):
        store = FeedbackStore()
        for conf, outcome in [
            (0.9, FeedbackOutcome.FAILED),
            (0.85, FeedbackOutcome.FAILED),
            (0.88, FeedbackOutcome.FAILED),
            (0.9, FeedbackOutcome.SUCCESS),
            (0.92, FeedbackOutcome.SUCCESS),
        ]:
            store.add(
                FeedbackRecord(
                    hypothesis_id="H",
                    piece_a="A",
                    piece_b="B",
                    rotation_tested=0,
                    outcome=outcome,
                    previous_confidence=conf,
                    updated_confidence=conf,
                )
            )
        cal = ConfidenceCalibrator(min_events=5)
        cal.fit(store)
        assert cal.fitted
        # Confidence near 1 must be pulled toward 0.5.
        assert cal.apply(0.95) < 0.95
        assert abs(cal.apply(0.5) - 0.5) < 0.2
