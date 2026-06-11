"""Pair scorers with a common interface for offline evaluation.

A scorer maps a puzzle scene to predictions for every ordered piece pair:

    {(piece_a, piece_b): {"compatibility": float in [0, 1],
                          "pose": (dx, dy, rotation_deg),
                          "uncertainty": float in [0, 1]}}

Three implementations mirror the pipeline's scoring modes: the deterministic
baseline, the trained Spatial-GNN, and their blend.
"""

from __future__ import annotations

from pathlib import Path

from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.graph_reasoning.compatibility_model import best_mating
from sparc_r.graph_reasoning.graph_builder import build_graph
from sparc_r.simulation.puzzle_generator import PuzzleScene

PairPredictions = dict[tuple[str, str], dict]


def _ordered_pairs(scene: PuzzleScene) -> list[tuple[str, str]]:
    ids = [p.piece_id for p in scene.pieces]
    return [(a, b) for a in ids for b in ids if a != b]


def _ensure_encoded(scene: PuzzleScene) -> None:
    if not scene.pieces[0].shape_embedding:
        encode_pieces(scene.pieces, piece_images=scene.piece_images)


class BaselineScorer:
    """Deterministic compatibility model (no learning)."""

    name = "baseline"

    def score(self, scene: PuzzleScene) -> PairPredictions:
        _ensure_encoded(scene)
        by_id = {p.piece_id: p for p in scene.pieces}
        out: PairPredictions = {}
        for a, b in _ordered_pairs(scene):
            mating = best_mating(by_id[a], by_id[b], scene.piece_size)
            if mating is None:
                out[(a, b)] = {
                    "compatibility": 0.0,
                    "pose": (0.0, 0.0, 0.0),
                    "uncertainty": 1.0,
                }
            else:
                out[(a, b)] = {
                    "compatibility": mating.compatibility,
                    "pose": (mating.dx, mating.dy, mating.rotation),
                    "uncertainty": 1.0 - mating.compatibility,
                }
        return out


class GNNScorer:
    """Trained Spatial-GNN; message passing over a fully connected graph
    (matching the training topology)."""

    name = "gnn"

    def __init__(self, checkpoint: str | Path, **model_kwargs) -> None:
        from sparc_r.graph_reasoning.spatial_gnn import SpatialGNN

        self.model = SpatialGNN.load_checkpoint(checkpoint, **model_kwargs)

    def score(self, scene: PuzzleScene) -> PairPredictions:
        from sparc_r.graph_reasoning.spatial_gnn import gnn_pair_predictions

        _ensure_encoded(scene)
        graph = build_graph(scene.pieces, topology="fully_connected")
        return gnn_pair_predictions(
            self.model, scene.pieces, graph, _ordered_pairs(scene)
        )


class BlendScorer:
    """Baseline compatibility blended with GNN scores (pipeline 'blend' mode).

    Pose comes from the baseline's discrete mating (as in the pipeline)."""

    name = "blend"

    def __init__(self, gnn_scorer: GNNScorer, blend_weight: float = 0.3) -> None:
        self.baseline = BaselineScorer()
        self.gnn = gnn_scorer
        self.w = blend_weight

    def score(self, scene: PuzzleScene) -> PairPredictions:
        base = self.baseline.score(scene)
        neural = self.gnn.score(scene)
        out: PairPredictions = {}
        for pair, b in base.items():
            g = neural[pair]
            out[pair] = {
                "compatibility": (1 - self.w) * b["compatibility"]
                + self.w * g["compatibility"],
                "pose": b["pose"],
                "uncertainty": (1 - self.w) * b["uncertainty"]
                + self.w * g["uncertainty"],
            }
        return out
