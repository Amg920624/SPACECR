"""Spatial-GNN reasoning core (refactored from "Enhanced Spatial-GNN rev-C").

A graph neural network over piece nodes that predicts, per candidate edge:

* a compatibility score in [0, 1];
* a relative pose (dx, dy, rotation) — rotation as (sin, cos) to avoid the
  angle wrap-around discontinuity;
* an aleatoric uncertainty estimate (learned log-variance), with optional
  MC-dropout epistemic uncertainty on top (see :mod:`uncertainty`).

The network supports variable piece counts and batching natively via
``edge_index`` + ``batch`` vectors (PyG convention), plus a dense/masked
entry point for padded batches. Attention weights are exposed per layer for
explainability.

Honesty note: the MVP ships this module *untrained*. The pipeline runs on
the deterministic baseline scorer by default (``gnn.enabled: false``); the
GNN's interfaces, shapes and gradients are unit-tested, and ``fit`` provides
a minimal supervised training loop on synthetic ground truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import networkx as nx
import torch
from torch import Tensor, nn

from sparc_r.api.schemas import Piece
from sparc_r.graph_reasoning.attention_layers import MultiHeadSpatialAttention

# The pose head's (dx, dy) outputs are in units of POSE_SCALE pixels.
POSE_SCALE = 100.0


class SpatialGNN(nn.Module):
    """Spatial graph reasoning network for assembly hypothesis scoring."""

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        color_block: tuple[int, int] = (16, 28),
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        # Slice of the node feature vector holding per-side mean colors
        # (4 sides x RGB, see encoders.color_encoder). Used to compute an
        # explicit 4x4 side-color cross-distance matrix per candidate pair —
        # a relational inductive bias without which the pair heads fail to
        # discover the "one quadrant of A matches one of B" structure.
        self.color_block = color_block
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                MultiHeadSpatialAttention(hidden_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

        # Pair heads see the GNN embeddings *and* the raw node features:
        # relational cues like "one color quadrant of A matches one of B"
        # survive in x but can be smeared by message passing, so the skip
        # connection is load-bearing for compatibility learning.
        pair_in = (hidden_dim + node_dim) * 2 + 3 + 16  # + (dx,dy,dist) + 4x4 colors
        # The pair vector mixes very different scales (normalized embeddings,
        # raw features, similarities); LayerNorm conditions it for the heads.
        self.pair_norm = nn.LayerNorm(pair_in)

        def head(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(pair_in, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim),
            )

        self.compat_head = head(1)
        self.pose_head = head(4)         # dx, dy, sin(rot), cos(rot)
        self.uncertainty_head = head(1)  # log-variance

    # ------------------------------------------------------------------
    def encode(self, x: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        """Message passing; returns node embeddings (N, hidden_dim)."""
        h = self.input_proj(x)
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + self.dropout(layer(h, pos, edge_index)))
        return h

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        candidate_edges: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Run reasoning and score candidate pairs.

        Parameters
        ----------
        x: (N, node_dim) node features. pos: (N, 2) centroids.
        edge_index: (2, E) message-passing topology.
        candidate_edges: (2, C) pairs to score; defaults to ``edge_index``.
        batch: (N,) graph id per node for batched scenes (PyG convention).
        """
        if candidate_edges is None:
            candidate_edges = edge_index
        h = self.encode(x, pos, edge_index)

        src, dst = candidate_edges
        delta = pos[dst] - pos[src]
        dist = delta.norm(dim=-1, keepdim=True)
        s0, s1 = self.color_block
        n_sides = (s1 - s0) // 3
        ca = x[src][:, s0:s1].view(-1, n_sides, 3)
        cb = x[dst][:, s0:s1].view(-1, n_sides, 3)
        # (E, 4, 4): similarity between every side color of A and of B.
        # The exp kernel rescales raw distances (matches ~0.01, mismatches
        # ~0.1) into a well-conditioned [0, 1] feature: ~0.8 vs ~0.1.
        color_cross = torch.exp(
            -(ca.unsqueeze(2) - cb.unsqueeze(1)).norm(dim=-1) / 0.05
        )
        pair = torch.cat(
            [
                h[src],
                h[dst],
                x[src],
                x[dst],
                delta / 100.0,
                dist / 100.0,
                color_cross.flatten(1),
            ],
            dim=-1,
        )
        pair = self.pair_norm(pair)

        compat = torch.sigmoid(self.compat_head(pair)).squeeze(-1)
        pose_raw = self.pose_head(pair)
        rot_sincos = torch.tanh(pose_raw[:, 2:4])
        rotation = torch.rad2deg(torch.atan2(rot_sincos[:, 0], rot_sincos[:, 1]))
        log_var = self.uncertainty_head(pair).squeeze(-1)
        # Map log-variance to a bounded uncertainty in [0, 1].
        uncertainty = 1.0 - torch.exp(-torch.exp(log_var).clamp(max=10.0))

        return {
            "node_embeddings": h,
            "compatibility": compat,
            "pose": torch.cat([pose_raw[:, :2], rotation.unsqueeze(-1)], dim=-1),
            "log_var": log_var,
            "uncertainty": uncertainty,
            "attention": self.attention_weights(),
            "batch": batch,
        }

    def forward_dense(
        self, x: Tensor, pos: Tensor, mask: Tensor
    ) -> dict[str, Tensor]:
        """Masked entry point for dense padded batches.

        ``x``: (B, N_max, F), ``pos``: (B, N_max, 2), ``mask``: (B, N_max)
        bool. Internally flattened to a sparse batched graph (fully connected
        within each scene, real nodes only).
        """
        b, n_max, _ = x.shape
        device = x.device
        node_lists, pos_lists, batch_ids = [], [], []
        edge_src, edge_dst = [], []
        offset = 0
        for g in range(b):
            valid = mask[g].nonzero(as_tuple=True)[0]
            k = len(valid)
            node_lists.append(x[g, valid])
            pos_lists.append(pos[g, valid])
            batch_ids.append(torch.full((k,), g, dtype=torch.long, device=device))
            idx = torch.arange(k, device=device) + offset
            src = idx.repeat_interleave(k)
            dst = idx.repeat(k)
            keep = src != dst
            edge_src.append(src[keep])
            edge_dst.append(dst[keep])
            offset += k
        flat_x = torch.cat(node_lists)
        flat_pos = torch.cat(pos_lists)
        edge_index = torch.stack([torch.cat(edge_src), torch.cat(edge_dst)])
        return self.forward(
            flat_x, flat_pos, edge_index, batch=torch.cat(batch_ids)
        )

    # ------------------------------------------------------------------
    def attention_weights(self) -> Optional[Tensor]:
        """Per-edge attention from the last layer's forward pass (E, heads)."""
        last = self.layers[-1].last_attention
        return last.mean(dim=-1) if last is not None else None

    # ------------------------------------------------------------------
    def fit(
        self,
        x: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        labels: Tensor,
        pose_targets: Optional[Tensor] = None,
        epochs: int = 50,
        lr: float = 1e-3,
        grad_accum_steps: int = 1,
    ) -> list[float]:
        """Minimal supervised training loop on one (or one batched) scene.

        ``labels``: (E,) 1.0 for true mating pairs. ``pose_targets``:
        optional (E, 3) [dx, dy, rotation_deg] supervised only on positives.
        Returns the loss history. Supports gradient accumulation for large
        graphs; mixed precision is left to callers via ``torch.autocast``.
        """
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        bce = nn.BCELoss()
        history: list[float] = []
        self.train()
        for epoch in range(epochs):
            opt.zero_grad()
            out = self.forward(x, pos, edge_index)
            loss = bce(out["compatibility"].clamp(1e-6, 1 - 1e-6), labels)
            if pose_targets is not None:
                pos_mask = labels > 0.5
                if pos_mask.any():
                    pred = out["pose"][pos_mask]
                    tgt = pose_targets[pos_mask]
                    loss = loss + 0.01 * nn.functional.mse_loss(
                        pred[:, :2] / 100.0, tgt[:, :2] / 100.0
                    )
                    ang_err = torch.deg2rad(pred[:, 2] - tgt[:, 2])
                    loss = loss + 0.1 * (1 - torch.cos(ang_err)).mean()
            (loss / grad_accum_steps).backward()
            if (epoch + 1) % grad_accum_steps == 0:
                opt.step()
                opt.zero_grad()
            history.append(float(loss.detach()))
        self.eval()
        return history

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": self.state_dict(), "node_dim": self.node_dim}, path
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, **kwargs) -> "SpatialGNN":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(node_dim=ckpt["node_dim"], **kwargs)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Bridging helpers
# ---------------------------------------------------------------------------


def scene_to_tensors(
    pieces: list[Piece], graph: nx.Graph
) -> tuple[Tensor, Tensor, Tensor, list[tuple[str, str]]]:
    """Convert pieces + networkx graph to GNN inputs.

    Returns (x, pos, edge_index, edge_keys) where ``edge_keys`` maps each
    column of ``edge_index`` back to (piece_id_src, piece_id_dst).
    """
    index = {p.piece_id: i for i, p in enumerate(pieces)}
    x = torch.tensor([p.feature_vector() for p in pieces], dtype=torch.float32)
    pos = torch.tensor([p.centroid for p in pieces], dtype=torch.float32)
    src, dst, keys = [], [], []
    for u, v in graph.edges():
        for a, b in ((u, v), (v, u)):  # undirected -> both directions
            src.append(index[a])
            dst.append(index[b])
            keys.append((a, b))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return x, pos, edge_index, keys


def gnn_pair_predictions(
    model: SpatialGNN,
    pieces: list[Piece],
    graph: nx.Graph,
    pairs: list[tuple[str, str]],
) -> dict[tuple[str, str], dict]:
    """Score arbitrary ordered (piece_a, piece_b) pairs with the GNN.

    Message passing runs over the spatial graph topology; the requested
    pairs are scored as candidate edges regardless of whether the graph
    connects them. Returns ``{(a, b): {compatibility, pose, uncertainty}}``
    with pose as (dx, dy, rotation_deg) of A relative to B.
    """
    if not pairs:
        return {}
    index = {p.piece_id: i for i, p in enumerate(pieces)}
    x = torch.tensor([p.feature_vector() for p in pieces], dtype=torch.float32)
    pos = torch.tensor([p.centroid for p in pieces], dtype=torch.float32)
    src, dst = [], []
    for u, v in graph.edges():
        src.extend([index[u], index[v]])
        dst.extend([index[v], index[u]])
    if not src:  # degenerate graph: self-loops keep message passing defined
        src = dst = list(range(len(pieces)))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    cand = torch.tensor(
        [[index[a] for a, _ in pairs], [index[b] for _, b in pairs]],
        dtype=torch.long,
    )
    model.eval()
    with torch.no_grad():
        out = model(x, pos, edge_index, candidate_edges=cand)
    return {
        pair: {
            "compatibility": float(out["compatibility"][i]),
            # The pose head predicts dx, dy in units of POSE_SCALE pixels.
            "pose": (
                float(out["pose"][i, 0]) * POSE_SCALE,
                float(out["pose"][i, 1]) * POSE_SCALE,
                float(out["pose"][i, 2]),
            ),
            "uncertainty": float(out["uncertainty"][i]),
        }
        for i, pair in enumerate(pairs)
    }


def gnn_edge_outputs(
    model: SpatialGNN, pieces: list[Piece], graph: nx.Graph
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Run the GNN over a scene; return per-pair attention, compatibility and
    uncertainty dicts keyed by (piece_a, piece_b)."""
    if graph.number_of_edges() == 0:
        return {}, {}, {}
    x, pos, edge_index, keys = scene_to_tensors(pieces, graph)
    model.eval()
    with torch.no_grad():
        out = model(x, pos, edge_index)
    attention = out["attention"]
    att = {}
    if attention is not None:
        att = {k: float(a) for k, a in zip(keys, attention)}
    compat = {k: float(c) for k, c in zip(keys, out["compatibility"])}
    unc = {k: float(u) for k, u in zip(keys, out["uncertainty"])}
    return att, compat, unc
