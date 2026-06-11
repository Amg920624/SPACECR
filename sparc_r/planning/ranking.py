"""Hypothesis ranking: combine all evidence into one configurable score.

    final_score =
        w_visual     * visual_compatibility
      + w_shape      * shape_compatibility
      + w_attention  * graph_attention_score
      + w_symbolic   * symbolic_rule_bonus
      + w_memory     * memory_bonus
      - w_uncertainty * uncertainty_penalty
      - w_failed      * failed_attempt_penalty

All weights come from ``configs/default.yaml`` (``ranking.weights``).
"""

from __future__ import annotations

from sparc_r.api.schemas import Hypothesis, ScoreBreakdown


def compute_final_score(breakdown: ScoreBreakdown, weights: dict) -> float:
    return float(
        weights["visual"] * breakdown.visual_compatibility
        + weights["shape"] * breakdown.shape_compatibility
        + weights.get("neural", 0.0) * breakdown.neural_compatibility
        + weights["attention"] * breakdown.graph_attention_score
        + weights["symbolic"] * breakdown.symbolic_rule_bonus
        + weights["memory"] * breakdown.memory_bonus
        - weights["uncertainty"] * breakdown.uncertainty_penalty
        - weights["failed"] * breakdown.failed_attempt_penalty
    )


def rank_hypotheses(
    hypotheses: list[Hypothesis],
    weights: dict,
    top_k: int = 10,
    min_score: float = -10.0,
) -> list[Hypothesis]:
    """Score, filter and sort hypotheses (descending final score)."""
    for hyp in hypotheses:
        hyp.final_score = compute_final_score(hyp.breakdown, weights)
    ranked = [h for h in hypotheses if h.final_score >= min_score]
    ranked.sort(key=lambda h: h.final_score, reverse=True)
    return ranked[:top_k]
