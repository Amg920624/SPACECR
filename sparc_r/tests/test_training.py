"""Tests: training dataset generation, label correctness, training smoke."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sparc_r.simulation.puzzle_generator import generate_puzzle
from sparc_r.training.dataset import (
    export_jsonl,
    generate_dataset,
    merge_samples,
    rotate_piece_features,
    rotated_side_order,
    scene_to_records,
)
from sparc_r.training.train_gnn import train


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_scenes=4, sizes=((3, 3),), seed=2000)


class TestRotationAugmentation:
    def test_side_order(self):
        assert rotated_side_order(0) == ["top", "right", "bottom", "left"]
        assert rotated_side_order(90) == ["left", "top", "right", "bottom"]
        assert rotated_side_order(180) == ["bottom", "left", "top", "right"]

    def test_color_quadrants_permuted(self):
        scene = generate_puzzle(rows=2, cols=2, seed=5)
        from sparc_r.encoders.piece_feature_encoder import encode_pieces

        encode_pieces(scene.pieces, piece_images=scene.piece_images)
        p = scene.pieces[0]
        base = np.asarray(rotate_piece_features(p, 0.0))
        rot = np.asarray(rotate_piece_features(p, 90.0))
        # Shape (first 16) and visual (28:36) blocks unchanged.
        assert np.allclose(base[:16], rot[:16])
        assert np.allclose(base[28:36], rot[28:36])
        # Color block permuted: world top (first quadrant) shows canonical left.
        canonical = base[16:28].reshape(4, 3)  # [top, right, bottom, left]
        rotated = rot[16:28].reshape(4, 3)
        assert np.allclose(rotated[0], canonical[3])  # top <- left
        assert np.allclose(rotated[1], canonical[0])  # right <- top
        # Edge-type block (36:40) permuted with the same side order.
        assert np.allclose(rot[36:40], base[36:40][[3, 0, 1, 2]])


class TestRecords:
    def test_positive_and_negative_counts(self, dataset):
        s = dataset[0]
        n_pos = sum(1 for r in s.records if r.label == 1)
        n_neg = sum(1 for r in s.records if r.label == 0)
        assert n_pos == 24  # 12 undirected adjacencies x 2 directions (3x3)
        # 9 pieces -> 72 ordered pairs, 24 positive: only 48 negatives exist,
        # so the 3:1 request is capped by availability.
        assert n_neg == 48

    def test_pose_labels_identifiable_frame(self):
        """Pose labels must be in B's presented frame: with no augmentation
        they equal the canonical solved-frame offsets and zero rotation."""
        scene = generate_puzzle(rows=2, cols=2, seed=6)
        rng = np.random.default_rng(0)
        rotations = {p.piece_id: 0.0 for p in scene.pieces}
        records = scene_to_records(scene, rotations, neg_ratio=0.0, rng=rng)
        for r in records:
            assert r.rotation == 0.0
            assert abs(r.dx) + abs(r.dy) == scene.piece_size

    def test_rotation_label_relative(self):
        scene = generate_puzzle(rows=1, cols=2, seed=6)
        rng = np.random.default_rng(0)
        a, b = (p.piece_id for p in scene.pieces)
        rotations = {a: 90.0, b: 180.0}
        records = scene_to_records(scene, rotations, neg_ratio=0.0, rng=rng)
        rec = next(r for r in records if r.piece_a == a)
        assert rec.rotation == 90.0  # theta_b - theta_a
        # A sits at canonical -x of B (A is left of B); rotating into B's
        # presented frame (theta_b = 180) flips the offset to +x.
        assert rec.dx == scene.piece_size and rec.dy == 0.0

    def test_solution_graph(self, dataset):
        g = dataset[0].solution
        assert g.number_of_nodes() == 9
        assert g.number_of_edges() == 12
        assert all("side" in d for _, _, d in g.edges(data=True))

    def test_export_jsonl(self, dataset, tmp_path):
        path = tmp_path / "pairs.jsonl"
        export_jsonl(dataset, path)
        lines = path.read_text().strip().splitlines()
        assert len(lines) == sum(len(s.records) + 1 for s in dataset)


class TestTensors:
    def test_scene_sample_shapes(self, dataset):
        s = dataset[0]
        assert s.x.shape == (9, 40)
        assert s.pos.shape == (9, 2)
        assert s.edge_index.shape == (2, 9 * 8)
        assert s.cand_edge_index.shape[1] == len(s.labels) == len(s.pose_targets)

    def test_merge_samples_block_diagonal(self, dataset):
        merged = merge_samples(dataset[:2])
        assert merged.x.shape[0] == 18
        # No cross-scene edges: indices of scene 2 start at offset 9.
        ei = merged.edge_index
        first = ei[:, : 9 * 8]
        second = ei[:, 9 * 8 :]
        assert int(first.max()) < 9 and int(second.min()) >= 9
        assert len(merged.labels) == sum(len(s.labels) for s in dataset[:2])


class TestTrainingSmoke:
    def test_train_improves_and_checkpoints(self, tmp_path):
        ckpt = tmp_path / "gnn.pt"
        result = train(
            n_scenes=8, epochs=30, lr=5e-3, checkpoint=ckpt, verbose=False,
            seed=3000,
        )
        assert ckpt.exists()
        assert len(result.history) == 30
        assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]

    def test_checkpoint_usable_by_pipeline(self, tmp_path):
        from sparc_r.config import load_config
        from sparc_r.pipeline import SparcPipeline

        ckpt = tmp_path / "gnn.pt"
        train(n_scenes=6, epochs=5, checkpoint=ckpt, verbose=False, seed=3000)
        cfg = load_config(
            overrides={
                "puzzle": {"rows": 2, "cols": 2, "seed": 4},
                "gnn": {"enabled": True, "mode": "only", "checkpoint": str(ckpt)},
                "simulation": {"max_steps": 10},
            }
        )
        pipe = SparcPipeline(cfg)
        output = pipe.reason()
        assert output.top_hypotheses
        assert any("GNN" in r for r in output.top_hypotheses[0].reasoning)
