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


class TestPerceptionNoise:
    def test_color_noise_perturbs_profiles(self):
        from sparc_r.perception.noise import apply_perception_noise

        scene = generate_puzzle(rows=2, cols=2, seed=8)
        before = np.asarray(scene.pieces[0].edge_color_profiles["top"])
        apply_perception_noise(
            scene.pieces, color_sigma=0.1, rng=np.random.default_rng(1)
        )
        after = np.asarray(scene.pieces[0].edge_color_profiles["top"])
        assert not np.allclose(before, after)
        assert after.min() >= 0.0 and after.max() <= 1.0

    def test_edge_flips_never_touch_flat(self):
        from sparc_r.perception.noise import apply_perception_noise

        scene = generate_puzzle(rows=3, cols=3, seed=8)
        flat_before = {
            (p.piece_id, s)
            for p in scene.pieces
            for s, e in p.edge_features.items()
            if e == EdgeType.FLAT
        }
        apply_perception_noise(
            scene.pieces, edge_flip_prob=1.0, rng=np.random.default_rng(1)
        )
        for p in scene.pieces:
            for s, e in p.edge_features.items():
                if (p.piece_id, s) in flat_before:
                    assert e == EdgeType.FLAT
                else:
                    assert e != EdgeType.FLAT  # all tab/blank flipped at p=1

    def test_periodic_style_is_ambiguous(self):
        """Periodic texture: edges at the same boundary phase look alike, so
        the color cue must NOT uniquely identify the true neighbor."""
        from sparc_r.encoders.color_encoder import edge_profile_similarity

        scene = generate_puzzle(rows=3, cols=3, seed=8, image_style="periodic")
        by_id = {p.piece_id: p for p in scene.pieces}
        pos_to_id = {pos: pid for pid, pos in scene.grid_positions.items()}
        center = by_id[pos_to_id[(1, 1)]]
        true_right = by_id[pos_to_id[(1, 2)]]
        far = by_id[pos_to_id[(1, 0)]]  # NOT the right neighbor
        sim_true = edge_profile_similarity(
            center.edge_color_profiles["right"], true_right.edge_color_profiles["left"]
        )
        sim_decoy = edge_profile_similarity(
            center.edge_color_profiles["right"], far.edge_color_profiles["left"]
        )
        assert abs(sim_true - sim_decoy) < 0.1  # decoy looks (almost) as good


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
