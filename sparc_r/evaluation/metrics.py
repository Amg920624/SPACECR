"""Evaluation metrics for SPARC-R.

Offline (scorer-level, against ground truth):
* top-k pair compatibility accuracy;
* relative pose error (translation px, rotation deg) on true pairs;
* uncertainty calibration: ECE, Brier score, uncertainty–error correlation.

Online (pipeline-level, from cognitive-loop traces):
* attempts to solve / success within budget;
* failure recovery rate: P(success at t+1 | failure at t).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sparc_r.api.schemas import FeedbackOutcome
from sparc_r.pipeline import StepResult
from sparc_r.simulation.puzzle_generator import PuzzleScene, true_relative_pose

PairPredictions = dict[tuple[str, str], dict]


# ---------------------------------------------------------------------------
# Offline metrics
# ---------------------------------------------------------------------------


def true_neighbor_sets(scene: PuzzleScene) -> dict[str, set[str]]:
    return {
        pid: set(scene.true_neighbors(pid).values()) for pid in scene.grid_positions
    }


def topk_accuracy(
    predictions: PairPredictions, scene: PuzzleScene, ks: tuple[int, ...] = (1, 5)
) -> dict[str, float]:
    """Fraction of pieces whose top-k scored partners include a true neighbor."""
    neighbors = true_neighbor_sets(scene)
    ids = [p.piece_id for p in scene.pieces]
    hits = {k: 0 for k in ks}
    for a in ids:
        ranked = sorted(
            (b for b in ids if b != a),
            key=lambda b: predictions[(a, b)]["compatibility"],
            reverse=True,
        )
        for k in ks:
            if set(ranked[:k]) & neighbors[a]:
                hits[k] += 1
    return {f"top{k}_accuracy": hits[k] / len(ids) for k in ks}


def pose_error(predictions: PairPredictions, scene: PuzzleScene) -> dict[str, float]:
    """Translation / rotation error of predicted relative poses on true pairs."""
    xy_errs, rot_errs = [], []
    for a in scene.grid_positions:
        for b in true_neighbor_sets(scene)[a]:
            truth = true_relative_pose(scene, a, b)
            assert truth is not None
            _, _, tdx, tdy, trot = truth
            pdx, pdy, prot = predictions[(a, b)]["pose"]
            xy_errs.append(float(np.hypot(pdx - tdx, pdy - tdy)))
            rot_errs.append(abs((prot - trot + 180.0) % 360.0 - 180.0))
    return {
        "pose_xy_error_px": float(np.mean(xy_errs)),
        "pose_rotation_error_deg": float(np.mean(rot_errs)),
    }


def calibration(
    predictions_per_scene: list[tuple[PairPredictions, PuzzleScene]],
    n_bins: int = 10,
) -> dict[str, float]:
    """Calibration of compatibility scores against adjacency ground truth.

    Returns expected calibration error (ECE), Brier score, and the Pearson
    correlation between predicted uncertainty and actual error (a useful
    uncertainty estimate should correlate positively with being wrong).
    """
    confidences, labels, uncertainties = [], [], []
    for predictions, scene in predictions_per_scene:
        neighbors = true_neighbor_sets(scene)
        for (a, b), pred in predictions.items():
            confidences.append(pred["compatibility"])
            labels.append(1.0 if b in neighbors[a] else 0.0)
            uncertainties.append(pred["uncertainty"])
    conf = np.asarray(confidences)
    y = np.asarray(labels)
    unc = np.asarray(uncertainties)

    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - y[mask].mean())

    err = np.abs(conf - y)
    if unc.std() > 1e-9 and err.std() > 1e-9:
        unc_corr = float(np.corrcoef(unc, err)[0, 1])
    else:
        unc_corr = 0.0
    return {
        "ece": float(ece),
        "brier": float(np.mean((conf - y) ** 2)),
        "uncertainty_error_correlation": unc_corr,
        "n_pairs": int(len(y)),
    }


def reliability_curve(
    predictions_per_scene: list[tuple[PairPredictions, PuzzleScene]],
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bin confidence means, bin empirical accuracy, bin counts) for plotting."""
    confidences, labels = [], []
    for predictions, scene in predictions_per_scene:
        neighbors = true_neighbor_sets(scene)
        for (a, b), pred in predictions.items():
            confidences.append(pred["compatibility"])
            labels.append(1.0 if b in neighbors[a] else 0.0)
    conf = np.asarray(confidences)
    y = np.asarray(labels)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    mean_conf, mean_acc, counts = [], [], []
    for b in range(n_bins):
        mask = bins == b
        counts.append(int(mask.sum()))
        mean_conf.append(float(conf[mask].mean()) if mask.any() else np.nan)
        mean_acc.append(float(y[mask].mean()) if mask.any() else np.nan)
    return np.asarray(mean_conf), np.asarray(mean_acc), np.asarray(counts)


# ---------------------------------------------------------------------------
# Online (trace) metrics
# ---------------------------------------------------------------------------


@dataclass
class RunMetrics:
    solved: bool
    attempts: int           # simulator executions performed
    successes: int
    pieces_placed: int
    pieces_total: int
    recovery_rate: float    # P(success at t+1 | failure at t); NaN if no failures
    mean_failure_streak: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def run_metrics(results: list[StepResult], pieces_total: int) -> RunMetrics:
    """Compute trace metrics from one pipeline run."""
    outcomes = [r.outcome for r in results if r.outcome is not None]
    successes = sum(1 for o in outcomes if o == FeedbackOutcome.SUCCESS)
    solved = bool(results and results[-1].solved)

    # Failure recovery: of the steps immediately following a failure, how
    # many succeeded? Memory should raise this by reranking after feedback.
    post_failure = [
        outcomes[i + 1] == FeedbackOutcome.SUCCESS
        for i in range(len(outcomes) - 1)
        if outcomes[i] != FeedbackOutcome.SUCCESS
    ]
    # NaN (not 1.0) when the run never failed: a failure-free run carries no
    # evidence about recovery behavior and must not inflate the aggregate.
    recovery = float(np.mean(post_failure)) if post_failure else float("nan")

    streaks, streak = [], 0
    for o in outcomes:
        if o != FeedbackOutcome.SUCCESS:
            streak += 1
        elif streak:
            streaks.append(streak)
            streak = 0
    if streak:
        streaks.append(streak)

    placed = successes + 1  # +1 for the seeded anchor
    return RunMetrics(
        solved=solved,
        attempts=len(outcomes),
        successes=successes,
        pieces_placed=placed,
        pieces_total=pieces_total,
        recovery_rate=recovery,
        mean_failure_streak=float(np.mean(streaks)) if streaks else 0.0,
    )


def aggregate_runs(runs: list[RunMetrics]) -> dict[str, float]:
    """Aggregate per-run metrics across seeds/sizes."""
    solved_runs = [r for r in runs if r.solved]
    return {
        "n_runs": len(runs),
        "success_rate": float(np.mean([r.solved for r in runs])),
        "mean_attempts_when_solved": (
            float(np.mean([r.attempts for r in solved_runs]))
            if solved_runs
            else float("nan")
        ),
        "mean_pieces_placed_fraction": float(
            np.mean([r.pieces_placed / r.pieces_total for r in runs])
        ),
        "mean_recovery_rate": float(
            np.nanmean([r.recovery_rate for r in runs])
            if any(not np.isnan(r.recovery_rate) for r in runs)
            else float("nan")
        ),
        "runs_with_failures": int(
            sum(1 for r in runs if not np.isnan(r.recovery_rate))
        ),
        "mean_failure_streak": float(np.mean([r.mean_failure_streak for r in runs])),
    }
