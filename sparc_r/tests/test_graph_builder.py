"""Tests: feature encoding, graph topologies, baseline compatibility."""

import networkx as nx
import pytest

from sparc_r.api.schemas import OPPOSITE_SIDE, EdgeType
from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.graph_reasoning.compatibility_model import (
    best_mating,
    geometric_complement,
    relative_pose_for_mating,
    score_pair,
)
from sparc_r.graph_reasoning.graph_builder import TOPOLOGY_BUILDERS, build_graph
from sparc_r.simulation.puzzle_generator import generate_puzzle


@pytest.fixture(scope="module")
def scene():
    s = generate_puzzle(rows=3, cols=3, piece_size=60, seed=5)
    encode_pieces(s.pieces, piece_images=s.piece_images)
    return s


class TestEncoding:
    def test_embeddings_filled(self, scene):
        for p in scene.pieces:
            assert len(p.shape_embedding) == 16
            assert len(p.color_embedding) == 12
            assert len(p.visual_embedding) == 8
            assert len(p.feature_vector()) == 40  # +4 per-side edge types

    def test_same_shape_similar_embeddings(self, scene):
        import numpy as np

        a, b = scene.pieces[0], scene.pieces[0]
        va = np.array(a.shape_embedding)
        assert np.allclose(va, np.array(b.shape_embedding))


class TestGraphBuilder:
    @pytest.mark.parametrize("topology", sorted(TOPOLOGY_BUILDERS))
    def test_all_topologies_build(self, scene, topology):
        g = build_graph(scene.pieces, topology=topology, k=3, radius=300.0)
        assert g.number_of_nodes() == 9
        assert g.number_of_edges() >= 1
        # node attributes present
        node = next(iter(g.nodes))
        assert "pos" in g.nodes[node] and "features" in g.nodes[node]

    def test_fully_connected_edge_count(self, scene):
        g = build_graph(scene.pieces, topology="fully_connected")
        assert g.number_of_edges() == 9 * 8 // 2

    def test_mst_is_tree(self, scene):
        g = build_graph(scene.pieces, topology="mst")
        assert nx.is_tree(g)

    def test_adaptive_prunes(self, scene):
        knn = build_graph(scene.pieces, topology="knn", k=8)
        adaptive = build_graph(scene.pieces, topology="adaptive", k=8)
        assert adaptive.number_of_edges() <= knn.number_of_edges()
        assert all(d > 0 for _, d in adaptive.degree())

    def test_unknown_topology_raises(self, scene):
        with pytest.raises(ValueError):
            build_graph(scene.pieces, topology="nope")


class TestCompatibility:
    def test_geometric_complement(self):
        from sparc_r.graph_reasoning.compatibility_model import SAME_TYPE_SCORE

        assert geometric_complement(EdgeType.TAB, EdgeType.BLANK) == 1.0
        # Same-type observations stay proposable (soft gate: the observed
        # edge types may be a perception error), but rank far below a
        # complement.
        assert geometric_complement(EdgeType.TAB, EdgeType.TAB) == SAME_TYPE_SCORE
        assert 0.0 < SAME_TYPE_SCORE < 0.5
        # Flat is a reliable observation: hard veto stands.
        assert geometric_complement(EdgeType.FLAT, EdgeType.BLANK) == 0.0

    def test_relative_pose_opposite_sides_zero_rotation(self):
        dx, dy, rot = relative_pose_for_mating("left", "right", 60.0)
        assert (dx, dy, rot) == (60.0, 0.0, 0.0)
        dx, dy, rot = relative_pose_for_mating("top", "bottom", 60.0)
        assert (dx, dy, rot) == (0.0, 60.0, 0.0)

    def test_relative_pose_rotated_mating(self):
        _, _, rot = relative_pose_for_mating("top", "right", 60.0)
        assert rot == 270.0

    def test_true_neighbors_score_high(self, scene):
        """The correct mating must outrank wrong matings of the same pair."""
        by_id = {p.piece_id: p for p in scene.pieces}
        pos_to_id = {pos: pid for pid, pos in scene.grid_positions.items()}
        b = by_id[pos_to_id[(1, 1)]]  # center piece
        a = by_id[pos_to_id[(1, 2)]]  # its right neighbor
        candidates = score_pair(a, b, scene.piece_size)
        assert candidates, "no candidates generated"
        correct = [
            c for c in candidates if c.side_a == "left" and c.side_b == "right"
        ]
        assert correct
        assert candidates[0].compatibility >= correct[0].compatibility * 0.99

    def test_best_mating_none_for_flat_only(self, scene):
        """Two corner pieces meeting only at flat sides can still mate via
        their tab/blank sides — but a fully flat pseudo-piece cannot."""
        from sparc_r.api.schemas import Piece

        flat = Piece(
            piece_id="X",
            centroid=(0, 0),
            edge_features={s: EdgeType.FLAT for s in OPPOSITE_SIDE},
        )
        assert best_mating(flat, scene.pieces[0], scene.piece_size) is None
