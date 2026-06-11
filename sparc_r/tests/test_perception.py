"""Tests: synthetic generation, scene rendering, detection, contour features."""

import numpy as np
import pytest

from sparc_r.api.schemas import OPPOSITE_SIDE, SIDES, EdgeType, PieceRole
from sparc_r.encoders.color_encoder import edge_profile_similarity
from sparc_r.perception.contour_extractor import classify_sides, contour_features
from sparc_r.perception.piece_detector import detect_pieces
from sparc_r.perception.synthetic_scene_loader import (
    load_pieces_direct,
    render_scene_image,
)
from sparc_r.simulation.puzzle_generator import (
    build_piece_contour,
    generate_puzzle,
    true_relative_pose,
)


@pytest.fixture(scope="module")
def scene():
    return generate_puzzle(rows=3, cols=4, piece_size=60, seed=1)


class TestPuzzleGenerator:
    def test_piece_count_and_ids(self, scene):
        assert len(scene.pieces) == 12
        assert len({p.piece_id for p in scene.pieces}) == 12

    def test_edge_types_complementary(self, scene):
        """Mating edges of grid neighbors must be tab/blank complements."""
        by_id = {p.piece_id: p for p in scene.pieces}
        for pid, pos in scene.grid_positions.items():
            for side, nb in scene.true_neighbors(pid).items():
                ea = by_id[pid].edge_features[side]
                eb = by_id[nb].edge_features[OPPOSITE_SIDE[side]]
                assert {ea, eb} == {EdgeType.TAB, EdgeType.BLANK}

    def test_border_edges_flat(self, scene):
        for p in scene.pieces:
            r, c = scene.grid_positions[p.piece_id]
            if r == 0:
                assert p.edge_features["top"] == EdgeType.FLAT
            if c == 0:
                assert p.edge_features["left"] == EdgeType.FLAT

    def test_roles(self, scene):
        roles = [p.role for p in scene.pieces]
        assert roles.count(PieceRole.CORNER) == 4
        assert roles.count(PieceRole.BORDER) == 2 * (3 - 2) + 2 * (4 - 2)
        assert roles.count(PieceRole.INTERIOR) == (3 - 2) * (4 - 2)

    def test_neighbor_color_profiles_match(self, scene):
        """Adjacent edges sampled from the same image must look continuous."""
        by_id = {p.piece_id: p for p in scene.pieces}
        for pid in scene.grid_positions:
            for side, nb in scene.true_neighbors(pid).items():
                sim = edge_profile_similarity(
                    by_id[pid].edge_color_profiles[side],
                    by_id[nb].edge_color_profiles[OPPOSITE_SIDE[side]],
                )
                assert sim > 0.7, f"{pid}.{side} vs {nb} similarity {sim}"

    def test_true_relative_pose(self, scene):
        pos_to_id = {pos: pid for pid, pos in scene.grid_positions.items()}
        a, b = pos_to_id[(0, 1)], pos_to_id[(0, 0)]  # a right of b
        truth = true_relative_pose(scene, a, b)
        assert truth == ("left", "right", 60.0, 0.0, 0.0)
        far = pos_to_id[(2, 3)]
        assert true_relative_pose(scene, far, b) is None

    def test_deterministic_with_seed(self):
        s1 = generate_puzzle(rows=2, cols=2, seed=7)
        s2 = generate_puzzle(rows=2, cols=2, seed=7)
        assert [p.edge_features for p in s1.pieces] == [
            p.edge_features for p in s2.pieces
        ]


class TestContours:
    def test_contour_closed_shape(self, scene):
        for p in scene.pieces:
            assert len(p.contour) >= 4
            stats = contour_features(np.array(p.contour))
            assert stats["area"] > 0
            assert 0 < stats["compactness"] <= 1.0

    def test_classify_sides_canonical(self):
        edge_types = {
            "top": EdgeType.FLAT,
            "right": EdgeType.TAB,
            "bottom": EdgeType.BLANK,
            "left": EdgeType.FLAT,
        }
        contour = np.array(build_piece_contour(edge_types, 60.0))
        result = classify_sides(contour, (0.0, 0.0), orientation=0.0)
        assert result == edge_types


class TestLoadingAndDetection:
    def test_load_pieces_direct(self, scene):
        pieces = load_pieces_direct(scene)
        assert len(pieces) == len(scene.pieces)
        assert all(set(p.edge_features) == set(SIDES) for p in pieces)

    def test_render_and_detect(self):
        # Spread pieces over a large area to avoid overlaps in this test.
        scene = generate_puzzle(
            rows=2, cols=2, piece_size=60, seed=3, scatter_area=(900, 700)
        )
        image = render_scene_image(scene)
        assert image.shape == (700, 900, 3)
        detected = detect_pieces(image)
        # Random scatter may overlap pieces; detection must find at least one
        # blob and centroids must lie inside the canvas.
        assert 1 <= len(detected) <= 4
        for d in detected:
            assert 0 <= d.centroid[0] <= 900
            assert 0 <= d.centroid[1] <= 700
            assert len(d.contour) >= 4
