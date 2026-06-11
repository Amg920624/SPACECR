"""Learning updates derived from accumulated feedback.

Stage 1 implements *calibration*: a scale-and-shift correction of predicted
confidence based on the observed gap between confidence on successes vs
failures. This is intentionally simple and statistical — it requires no
gradient training — but exposes the interface (``fit`` / ``apply``) that a
learned recalibrator (e.g. Platt scaling or GNN fine-tuning on feedback
batches) will implement in later stages.
"""

from __future__ import annotations

from sparc_r.memory.feedback_store import FeedbackStore


class ConfidenceCalibrator:
    """Adjusts raw confidence using observed success/failure statistics."""

    def __init__(self, min_events: int = 5) -> None:
        self.min_events = min_events
        self.scale = 1.0
        self.shift = 0.0
        self.fitted = False

    def fit(self, store: FeedbackStore) -> None:
        """Estimate a linear correction from the feedback history.

        If the system is overconfident on failures (mean failure confidence
        close to mean success confidence), confidence gets compressed toward
        0.5; a clean separation leaves predictions nearly untouched.
        """
        stats = store.calibration_stats()
        n = stats["n_success"] + stats["n_failure"]
        if n < self.min_events or not (stats["n_success"] and stats["n_failure"]):
            return
        gap = stats["mean_confidence_on_success"] - stats["mean_confidence_on_failure"]
        # gap in [0, 1]: 1 = perfectly separated, 0 = uninformative confidence.
        self.scale = max(0.25, min(1.0, gap * 2.0))
        self.shift = 0.5 * (1.0 - self.scale)
        self.fitted = True

    def apply(self, confidence: float) -> float:
        return float(min(1.0, max(0.0, self.shift + self.scale * confidence)))
