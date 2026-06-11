"""Tests: Spatial-GNN forward pass, masking, batching, training, checkpoints."""

import pytest

torch = pytest.importorskip("torch")

from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.graph_reasoning.graph_builder import build_graph
from sparc_r.graph_reasoning.spatial_gnn import (
    SpatialGNN,
    gnn_edge_outputs,
    scene_to_tensors,
)
from sparc_r.graph_reasoning.uncertainty import (
    combine_uncertainties,
    margin_uncertainty,
    mc_dropout_uncertainty,
)
from sparc_r.simulation.puzzle_generator import generate_puzzle


@pytest.fixture(scope="module")
def setup():
    scene = generate_puzzle(rows=3, cols=3, piece_size=60, seed=2)
    encode_pieces(scene.pieces, piece_images=scene.piece_images)
    graph = build_graph(scene.pieces, topology="knn", k=4)
    x, pos, edge_index, keys = scene_to_tensors(scene.pieces, graph)
    model = SpatialGNN(node_dim=x.shape[1], hidden_dim=32, num_layers=2, num_heads=4)
    model.eval()
    return scene, graph, model, x, pos, edge_index, keys


class TestForward:
    def test_output_shapes(self, setup):
        _, _, model, x, pos, edge_index, keys = setup
        out = model(x, pos, edge_index)
        e = edge_index.shape[1]
        assert out["node_embeddings"].shape == (x.shape[0], 32)
        assert out["compatibility"].shape == (e,)
        assert out["pose"].shape == (e, 3)
        assert out["uncertainty"].shape == (e,)
        assert len(keys) == e

    def test_score_ranges(self, setup):
        _, _, model, x, pos, edge_index, _ = setup
        out = model(x, pos, edge_index)
        assert torch.all(out["compatibility"] >= 0) and torch.all(
            out["compatibility"] <= 1
        )
        assert torch.all(out["uncertainty"] >= 0) and torch.all(
            out["uncertainty"] <= 1
        )
        assert torch.all(out["pose"][:, 2] >= -180) and torch.all(
            out["pose"][:, 2] <= 180
        )

    def test_attention_exposed_and_normalized(self, setup):
        _, _, model, x, pos, edge_index, _ = setup
        out = model(x, pos, edge_index)
        att = out["attention"]
        assert att is not None and att.shape == (edge_index.shape[1],)
        # Attention over each target node's incoming edges sums to ~1.
        sums = torch.zeros(x.shape[0]).index_add_(0, edge_index[1], att)
        targets = edge_index[1].unique()
        assert torch.allclose(sums[targets], torch.ones(len(targets)), atol=1e-4)

    def test_variable_piece_count(self, setup):
        """Same model handles graphs of different sizes (no fixed N)."""
        _, _, model, *_ = setup
        for n in (3, 7):
            scene = generate_puzzle(rows=1, cols=n, piece_size=60, seed=n)
            encode_pieces(scene.pieces, piece_images=scene.piece_images)
            g = build_graph(scene.pieces, topology="fully_connected")
            x, pos, ei, _ = scene_to_tensors(scene.pieces, g)
            out = model(x, pos, ei)
            assert out["compatibility"].shape == (ei.shape[1],)

    def test_dense_masked_batching(self, setup):
        _, _, model, *_ = setup
        b, n_max, f = 2, 6, model.node_dim
        x = torch.randn(b, n_max, f)
        pos = torch.rand(b, n_max, 2) * 200
        mask = torch.zeros(b, n_max, dtype=torch.bool)
        mask[0, :4] = True  # scene 0 has 4 pieces
        mask[1, :6] = True  # scene 1 has 6 pieces
        out = model.forward_dense(x, pos, mask)
        assert out["node_embeddings"].shape[0] == 10
        # No cross-scene edges: 4*3 + 6*5 directed candidate edges.
        assert out["compatibility"].shape == (4 * 3 + 6 * 5,)
        assert out["batch"].tolist() == [0] * 4 + [1] * 6


class TestTraining:
    def test_gradients_flow(self, setup):
        _, _, _, x, pos, edge_index, _ = setup
        model = SpatialGNN(node_dim=x.shape[1], hidden_dim=32, num_layers=2)
        out = model(x, pos, edge_index)
        loss = out["compatibility"].mean() + out["pose"].abs().mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)

    def test_fit_reduces_loss(self, setup):
        _, _, _, x, pos, edge_index, _ = setup
        torch.manual_seed(0)
        model = SpatialGNN(node_dim=x.shape[1], hidden_dim=32, num_layers=2)
        labels = (torch.rand(edge_index.shape[1]) > 0.7).float()
        history = model.fit(x, pos, edge_index, labels, epochs=30)
        assert history[-1] < history[0]

    def test_checkpoint_roundtrip(self, setup, tmp_path):
        _, _, model, x, pos, edge_index, _ = setup
        path = tmp_path / "ckpt.pt"
        model.save_checkpoint(path)
        loaded = SpatialGNN.load_checkpoint(
            path, hidden_dim=32, num_layers=2, num_heads=4
        )
        out1 = model(x, pos, edge_index)
        out2 = loaded(x, pos, edge_index)
        assert torch.allclose(out1["compatibility"], out2["compatibility"])


class TestUncertainty:
    def test_mc_dropout(self, setup):
        _, _, model, x, pos, edge_index, _ = setup
        result = mc_dropout_uncertainty(model, x, pos, edge_index, n_samples=4)
        assert result["mean"].shape == (edge_index.shape[1],)
        assert torch.all(result["std"] >= 0)

    def test_margin_uncertainty(self):
        assert margin_uncertainty([]) == 1.0
        assert margin_uncertainty([0.9, 0.1]) < margin_uncertainty([0.5, 0.5])

    def test_combine(self):
        assert combine_uncertainties(0.0, 0.0) == 0.0
        assert combine_uncertainties(1.0, 0.0) == 1.0
        assert 0 < combine_uncertainties(0.3, 0.3) < 0.6


class TestBridge:
    def test_gnn_edge_outputs(self, setup):
        scene, graph, model, *_ = setup
        att, compat, unc = gnn_edge_outputs(model, scene.pieces, graph)
        assert len(compat) == 2 * graph.number_of_edges()
        for key in compat:
            assert key[0] != key[1]
            assert 0 <= compat[key] <= 1
            assert 0 <= unc[key] <= 1
