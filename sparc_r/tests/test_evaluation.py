"""Tests: evaluation metrics, scorers, ablation switches."""

import pytest

from sparc_r.api.schemas import FeedbackOutcome, ReasoningOutput
from sparc_r.config import load_config
from sparc_r.evaluation.metrics import (
    aggregate_runs,
    calibration,
    pose_error,
    run_metrics,
    topk_accuracy,
)
from sparc_r.evaluation.scorers import BaselineScorer
from sparc_r.pipeline import SparcPipeline, StepResult
from sparc_r.simulation.puzzle_generator import generate_puzzle


@pytest.fixture(scope="module")
def scene():
    return generate_puzzle(rows=3, cols=3, piece_size=80, seed=7000)


def perfect_predictions(scene):
    """Oracle scorer: compatibility 1 for true neighbors, 0 otherwise."""
    from sparc_r.simulation.puzzle_generator import true_relative_pose

    out = {}
    ids = [p.piece_id for p in scene.pieces]
    for a in ids:
        for b in ids:
            if a == b:
                continue
            truth = true_relative_pose(scene, a, b)
            if truth is None:
                out[(a, b)] = {"compatibility": 0.0, "pose": (0, 0, 0), "uncertainty": 1.0}
            else:
                _, _, dx, dy, rot = truth
                out[(a, b)] = {
                    "compatibility": 1.0,
                    "pose": (dx, dy, rot),
                    "uncertainty": 0.0,
                }
    return out


class TestOfflineMetrics:
    def test_oracle_scores_perfectly(self, scene):
        preds = perfect_predictions(scene)
        acc = topk_accuracy(preds, scene)
        assert acc["top1_accuracy"] == 1.0
        assert acc["top5_accuracy"] == 1.0
        pose = pose_error(preds, scene)
        assert pose["pose_xy_error_px"] == 0.0
        assert pose["pose_rotation_error_deg"] == 0.0
        cal = calibration([(preds, scene)])
        assert cal["ece"] == pytest.approx(0.0)
        assert cal["brier"] == pytest.approx(0.0)

    def test_baseline_scorer_beats_chance(self, scene):
        preds = BaselineScorer().score(scene)
        acc = topk_accuracy(preds, scene)
        # 9 pieces: random top-1 would hit a true neighbor ~2-4/8 of the time.
        assert acc["top1_accuracy"] > 0.5
        assert acc["top5_accuracy"] >= acc["top1_accuracy"]

    def test_calibration_range(self, scene):
        preds = BaselineScorer().score(scene)
        cal = calibration([(preds, scene)])
        assert 0.0 <= cal["ece"] <= 1.0
        assert 0.0 <= cal["brier"] <= 1.0
        assert cal["n_pairs"] == 9 * 8


def fake_step(outcome, solved=False):
    return StepResult(
        reasoning=ReasoningOutput(), outcome=outcome, solved=solved
    )


class TestTraceMetrics:
    def test_run_metrics_recovery(self):
        S, F = FeedbackOutcome.SUCCESS, FeedbackOutcome.FAILED
        results = [fake_step(o) for o in (F, S, F, F, S)]
        results[-1].solved = True
        m = run_metrics(results, pieces_total=4)
        assert m.solved and m.attempts == 5 and m.successes == 2
        # Failures at t=0,2,3 -> next steps: S, F, S -> recovery 2/3.
        assert m.recovery_rate == pytest.approx(2 / 3)
        assert m.mean_failure_streak == pytest.approx(1.5)

    def test_aggregate(self):
        S = FeedbackOutcome.SUCCESS
        runs = [
            run_metrics([fake_step(S, solved=True)], pieces_total=2),
            run_metrics([fake_step(FeedbackOutcome.FAILED)], pieces_total=2),
        ]
        agg = aggregate_runs(runs)
        assert agg["success_rate"] == 0.5
        assert agg["mean_attempts_when_solved"] == 1.0


class TestAblationSwitches:
    def _cfg(self, memory: bool, rules: bool):
        return load_config(
            overrides={
                "puzzle": {"rows": 2, "cols": 2, "seed": 7100},
                "memory": {"enabled": memory},
                "symbolic_rules": {"enabled": rules},
                "simulation": {"max_steps": 24},
            }
        )

    def test_memory_off_repeats_failures(self):
        pipe = SparcPipeline(self._cfg(memory=False, rules=True))
        results = pipe.run()
        attempts = [
            (r.memory_record.piece_a, r.memory_record.piece_b,
             r.memory_record.rotation_tested)
            for r in results
            if r.memory_record is not None
        ]
        failures = [
            r for r in results if r.outcome and r.outcome != FeedbackOutcome.SUCCESS
        ]
        # Without memory, a failure leaves the ranking unchanged, so the run
        # either never fails or repeats an identical attempt.
        if failures:
            assert len(attempts) != len(set(attempts))

    def test_memory_on_never_repeats(self):
        pipe = SparcPipeline(self._cfg(memory=True, rules=True))
        results = pipe.run()
        attempts = [
            (r.memory_record.piece_a, r.memory_record.piece_b,
             r.memory_record.rotation_tested)
            for r in results
            if r.memory_record is not None
        ]
        assert len(attempts) == len(set(attempts))

    def test_rules_off_removes_bonus(self):
        pipe = SparcPipeline(self._cfg(memory=True, rules=False))
        output = pipe.reason()
        assert all(
            h.breakdown.symbolic_rule_bonus == 0.0 for h in output.top_hypotheses
        )
