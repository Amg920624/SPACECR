"""Append-only log of all feedback events, with optional JSON persistence.

Separate from :class:`HypothesisMemory` on purpose: the memory holds the
*current belief* per (pair, rotation), while this store keeps the full
history — needed for uncertainty calibration, audits and the dashboard's
history table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from sparc_r.api.schemas import FeedbackOutcome, FeedbackRecord


class FeedbackStore:
    """Chronological record of every feedback event."""

    def __init__(self, persist_path: Optional[str | Path] = None) -> None:
        self._events: list[FeedbackRecord] = []
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            self.load()

    def add(self, record: FeedbackRecord) -> None:
        self._events.append(record)
        if self._persist_path:
            self.save()

    def all_events(self) -> list[FeedbackRecord]:
        return list(self._events)

    def outcome_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ev in self._events:
            counts[ev.outcome.value] = counts.get(ev.outcome.value, 0) + 1
        return counts

    def calibration_stats(self) -> dict[str, float]:
        """Mean predicted confidence on successes vs failures.

        A well-calibrated system should show a clear gap; the uncertainty
        module uses this to rescale confidence estimates.
        """
        succ = [
            e.previous_confidence
            for e in self._events
            if e.outcome == FeedbackOutcome.SUCCESS
        ]
        fail = [
            e.previous_confidence
            for e in self._events
            if e.outcome != FeedbackOutcome.SUCCESS
        ]
        return {
            "mean_confidence_on_success": sum(succ) / len(succ) if succ else 0.0,
            "mean_confidence_on_failure": sum(fail) / len(fail) if fail else 0.0,
            "n_success": float(len(succ)),
            "n_failure": float(len(fail)),
        }

    # ------------------------------------------------------------------
    def save(self) -> None:
        assert self._persist_path is not None
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = [e.model_dump() for e in self._events]
        self._persist_path.write_text(json.dumps(data, indent=2, default=str))

    def load(self) -> None:
        assert self._persist_path is not None
        data = json.loads(self._persist_path.read_text())
        self._events = [FeedbackRecord.model_validate(e) for e in data]
