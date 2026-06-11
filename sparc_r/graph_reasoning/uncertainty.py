"""Uncertainty estimation utilities.

Two complementary sources:

* **Aleatoric** — the GNN's learned log-variance head (returned by
  ``SpatialGNN.forward`` as ``uncertainty``);
* **Epistemic** — MC-dropout: multiple stochastic forward passes; the spread
  of the compatibility predictions measures model uncertainty.

Plus a margin-based heuristic used by the non-neural baseline path.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from sparc_r.graph_reasoning.spatial_gnn import SpatialGNN


def mc_dropout_uncertainty(
    model: SpatialGNN,
    x: Tensor,
    pos: Tensor,
    edge_index: Tensor,
    n_samples: int = 8,
) -> dict[str, Tensor]:
    """Epistemic uncertainty via MC dropout.

    Returns mean and std of the per-edge compatibility over ``n_samples``
    stochastic passes (dropout active).
    """
    model.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(x, pos, edge_index)
            preds.append(out["compatibility"])
    model.eval()
    stacked = torch.stack(preds)  # (S, E)
    return {"mean": stacked.mean(dim=0), "std": stacked.std(dim=0)}


def margin_uncertainty(scores: list[float]) -> float:
    """Heuristic uncertainty for the baseline: small top-2 margin = ambiguous.

    ``scores``: candidate compatibility scores for one decision, any order.
    Returns a value in [0, 1].
    """
    if not scores:
        return 1.0
    s = sorted(scores, reverse=True)
    top = s[0]
    margin = top - s[1] if len(s) > 1 else top
    # Low best-score and low margin both increase uncertainty.
    return float(np.clip(1.0 - 0.5 * top - 0.5 * margin, 0.0, 1.0))


def combine_uncertainties(aleatoric: float, epistemic: float) -> float:
    """Combine independent uncertainty sources (complement product)."""
    return float(1.0 - (1.0 - aleatoric) * (1.0 - epistemic))
