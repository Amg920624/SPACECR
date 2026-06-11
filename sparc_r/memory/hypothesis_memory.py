"""Hypothesis memory: what has been tried, what worked, what failed and why.

This is the core of SPARC-R's "update its beliefs" behavior. Every attempted
hypothesis is recorded with its outcome, tested rotation, failure reason and
confidence trajectory. The ranking layer queries this memory to penalize
repeats of failed attempts and to boost directions consistent with confirmed
matches.

Keys are (piece_a, piece_b, rotation bucket) with the pair order normalized,
so "A onto B at 90°" and a retry of the same physical relation hit the same
record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from sparc_r.api.schemas import FeedbackOutcome, HypothesisMemoryRecord

FAILURE_OUTCOMES = {
    FeedbackOutcome.FAILED,
    FeedbackOutcome.PHYSICALLY_IMPOSSIBLE,
    FeedbackOutcome.VISUALLY_PLAUSIBLE_GEOMETRICALLY_WRONG,
}


def _key(piece_a: str, piece_b: str, rotation: float) -> str:
    """Normalized key: unordered pair + rotation bucketed to 90 degrees."""
    a, b = sorted((piece_a, piece_b))
    bucket = int(round(rotation / 90.0)) % 4 * 90
    return f"{a}|{b}|{bucket}"


class HypothesisMemory:
    """In-memory store of attempt records with optional JSON persistence."""

    def __init__(self, persist_path: Optional[str | Path] = None) -> None:
        self._records: dict[str, HypothesisMemoryRecord] = {}
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            self.load()

    # ------------------------------------------------------------------
    def record(self, rec: HypothesisMemoryRecord) -> HypothesisMemoryRecord:
        """Insert or update the attempt record for this (pair, rotation)."""
        key = _key(rec.piece_a, rec.piece_b, rec.rotation_tested)
        existing = self._records.get(key)
        if existing is not None:
            rec.attempts = existing.attempts + 1
        self._records[key] = rec
        if self._persist_path:
            self.save()
        return rec

    def lookup(
        self, piece_a: str, piece_b: str, rotation: float
    ) -> Optional[HypothesisMemoryRecord]:
        return self._records.get(_key(piece_a, piece_b, rotation))

    def failed_attempts(self, piece_a: str, piece_b: str, rotation: float) -> int:
        rec = self.lookup(piece_a, piece_b, rotation)
        if rec is None or rec.result not in FAILURE_OUTCOMES:
            return 0
        return rec.attempts

    def any_failure(self, piece_a: str, piece_b: str) -> bool:
        """Has *any* rotation of this pair failed before?"""
        a, b = sorted((piece_a, piece_b))
        prefix = f"{a}|{b}|"
        return any(
            k.startswith(prefix) and r.result in FAILURE_OUTCOMES
            for k, r in self._records.items()
        )

    # Failure reasons that rule out the *pair* at every rotation, not just
    # the tested one (e.g. the simulator verified the pieces are not
    # adjacent in the assembly at all).
    PAIR_LEVEL_REASONS = {"pieces_not_adjacent", "physically_impossible"}

    def pair_impossible(self, piece_a: str, piece_b: str) -> bool:
        """True when a past failure ruled out this pair entirely."""
        a, b = sorted((piece_a, piece_b))
        prefix = f"{a}|{b}|"
        return any(
            k.startswith(prefix)
            and (
                r.failure_reason in self.PAIR_LEVEL_REASONS
                or r.result == FeedbackOutcome.PHYSICALLY_IMPOSSIBLE
            )
            for k, r in self._records.items()
        )

    def confirmed(self, piece_a: str, piece_b: str) -> bool:
        a, b = sorted((piece_a, piece_b))
        prefix = f"{a}|{b}|"
        return any(
            k.startswith(prefix) and r.result == FeedbackOutcome.SUCCESS
            for k, r in self._records.items()
        )

    def all_records(self) -> list[HypothesisMemoryRecord]:
        return list(self._records.values())

    def confirmed_pairs(self) -> list[tuple[str, str]]:
        return [
            (r.piece_a, r.piece_b)
            for r in self._records.values()
            if r.result == FeedbackOutcome.SUCCESS
        ]

    # ------------------------------------------------------------------
    def save(self) -> None:
        assert self._persist_path is not None
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: r.model_dump() for k, r in self._records.items()}
        self._persist_path.write_text(json.dumps(data, indent=2, default=str))

    def load(self) -> None:
        assert self._persist_path is not None
        data = json.loads(self._persist_path.read_text())
        self._records = {
            k: HypothesisMemoryRecord.model_validate(v) for k, v in data.items()
        }
