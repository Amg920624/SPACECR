"""Spatial memory: the system's evolving spatial theory of the assembly.

Tracks piece roles (corner/border/interior), placement status, and confirmed
subassemblies (connected components of confirmed matches, maintained with
union-find). Symbolic rules consult this memory to implement behaviors like
"corners first" and "preserve confirmed subassemblies".
"""

from __future__ import annotations

from sparc_r.api.schemas import Piece, PieceRole, PieceStatus


class SpatialMemory:
    """Scene-level spatial state shared across reasoning iterations."""

    def __init__(self, pieces: list[Piece]) -> None:
        self.pieces: dict[str, Piece] = {p.piece_id: p for p in pieces}
        self._parent: dict[str, str] = {p.piece_id: p.piece_id for p in pieces}
        self._occupied_sides: dict[str, set[str]] = {p.piece_id: set() for p in pieces}

    # -- union-find over confirmed matches ------------------------------
    def _find(self, pid: str) -> str:
        while self._parent[pid] != pid:
            self._parent[pid] = self._parent[self._parent[pid]]
            pid = self._parent[pid]
        return pid

    def confirm_match(self, piece_a: str, piece_b: str) -> None:
        """Record a confirmed physical join: merge subassemblies."""
        ra, rb = self._find(piece_a), self._find(piece_b)
        if ra != rb:
            self._parent[ra] = rb
        self.pieces[piece_a].status = PieceStatus.PLACED
        self.pieces[piece_b].status = PieceStatus.PLACED

    def same_subassembly(self, piece_a: str, piece_b: str) -> bool:
        return self._find(piece_a) == self._find(piece_b)

    def subassembly_size(self, piece_id: str) -> int:
        root = self._find(piece_id)
        return sum(1 for pid in self.pieces if self._find(pid) == root)

    def subassemblies(self) -> list[set[str]]:
        groups: dict[str, set[str]] = {}
        for pid in self.pieces:
            groups.setdefault(self._find(pid), set()).add(pid)
        return [g for g in groups.values() if len(g) > 1]

    # -- side occupancy ---------------------------------------------------
    def occupy_side(self, piece_id: str, side: str) -> None:
        """Mark a side as physically joined (no further mating possible)."""
        self._occupied_sides[piece_id].add(side)

    def open_sides(self, piece_id: str) -> set[str]:
        piece = self.pieces[piece_id]
        return set(piece.edge_features) - self._occupied_sides[piece_id]

    # -- roles & status ---------------------------------------------------
    def role(self, piece_id: str) -> PieceRole:
        return self.pieces[piece_id].role

    def placed_ids(self) -> set[str]:
        return {
            pid
            for pid, p in self.pieces.items()
            if p.status in (PieceStatus.PLACED, PieceStatus.LOCKED)
        }

    def unplaced_ids(self) -> set[str]:
        return {
            pid
            for pid, p in self.pieces.items()
            if p.status == PieceStatus.UNPLACED
        }

    def update_piece(self, piece: Piece) -> None:
        self.pieces[piece.piece_id] = piece
