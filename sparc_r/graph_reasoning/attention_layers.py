"""Multi-head spatial attention layers for the Spatial-GNN.

The attention layer is a PyG ``MessagePassing`` module whose attention
logits depend on both node embeddings and a relative-position encoding
(offset, distance, bearing). Attention weights from the last forward pass
are kept on the module so the explainability layer can surface them.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class RelPosEncoder(nn.Module):
    """Encode the relative position between two nodes: (dx, dy, dist, sin, cos)."""

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(5, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, pos_i: Tensor, pos_j: Tensor) -> Tensor:
        delta = pos_j - pos_i
        dist = delta.norm(dim=-1, keepdim=True)
        safe = dist.clamp(min=1e-6)
        feats = torch.cat([delta / 100.0, dist / 100.0, delta / safe], dim=-1)
        return self.mlp(feats)


class MultiHeadSpatialAttention(MessagePassing):
    """One round of spatially-conditioned multi-head attention message passing."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__(aggr="add", node_dim=0)
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.rel_pos = RelPosEncoder(dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # (E, num_heads) attention weights from the last forward pass,
        # exposed for explainability.
        self.last_attention: Tensor | None = None

    def forward(self, x: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        return self.propagate(edge_index, x=x, pos=pos)

    def message(
        self,
        x_i: Tensor,
        x_j: Tensor,
        pos_i: Tensor,
        pos_j: Tensor,
        index: Tensor,
    ) -> Tensor:
        rel = self.rel_pos(pos_i, pos_j)
        q = self.q(x_i).view(-1, self.num_heads, self.head_dim)
        k = self.k(x_j + rel).view(-1, self.num_heads, self.head_dim)
        v = self.v(x_j + rel).view(-1, self.num_heads, self.head_dim)

        logits = (q * k).sum(dim=-1) / self.head_dim**0.5  # (E, heads)
        alpha = softmax(logits, index)  # normalized over each target's edges
        self.last_attention = alpha.detach()
        alpha = self.dropout(alpha)
        return (v * alpha.unsqueeze(-1)).view(-1, self.dim)

    def update(self, aggr_out: Tensor) -> Tensor:
        return self.out(aggr_out)
