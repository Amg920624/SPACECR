"""Spatial graph construction over puzzle pieces.

Pieces become nodes (with their feature vectors); edges encode "these two
pieces are worth reasoning about together". Multiple topology strategies are
supported — fully connected, KNN, radius, Delaunay, MST, and adaptive
pruning — selected by config. The graph is a :class:`networkx.Graph` so the
rest of the system (baseline scorer, GNN, visualization) shares one
representation.
"""

from __future__ import annotations

from typing import Callable, Optional

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, distance_matrix

from sparc_r.api.schemas import Piece


def _positions(pieces: list[Piece]) -> np.ndarray:
    return np.array([p.centroid for p in pieces], dtype=np.float64)


def _base_graph(pieces: list[Piece]) -> nx.Graph:
    g = nx.Graph()
    for i, p in enumerate(pieces):
        g.add_node(
            p.piece_id,
            index=i,
            pos=tuple(p.centroid),
            features=p.feature_vector(),
            role=p.role.value,
            status=p.status.value,
        )
    return g


def _add_edge(g: nx.Graph, pieces: list[Piece], i: int, j: int, dist: float) -> None:
    g.add_edge(pieces[i].piece_id, pieces[j].piece_id, distance=float(dist))


def build_fully_connected(pieces: list[Piece]) -> nx.Graph:
    g = _base_graph(pieces)
    pos = _positions(pieces)
    d = distance_matrix(pos, pos)
    n = len(pieces)
    for i in range(n):
        for j in range(i + 1, n):
            _add_edge(g, pieces, i, j, d[i, j])
    return g


def build_knn(pieces: list[Piece], k: int = 6) -> nx.Graph:
    g = _base_graph(pieces)
    pos = _positions(pieces)
    n = len(pieces)
    if n < 2:
        return g
    d = distance_matrix(pos, pos)
    k = min(k, n - 1)
    for i in range(n):
        nearest = np.argsort(d[i])[1 : k + 1]
        for j in nearest:
            _add_edge(g, pieces, i, int(j), d[i, j])
    return g


def build_radius(pieces: list[Piece], radius: float = 200.0) -> nx.Graph:
    g = _base_graph(pieces)
    pos = _positions(pieces)
    n = len(pieces)
    d = distance_matrix(pos, pos)
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] <= radius:
                _add_edge(g, pieces, i, j, d[i, j])
    return g


def build_delaunay(pieces: list[Piece]) -> nx.Graph:
    g = _base_graph(pieces)
    pos = _positions(pieces)
    n = len(pieces)
    if n < 3:
        return build_fully_connected(pieces)
    try:
        tri = Delaunay(pos)
    except Exception:  # degenerate (collinear) layouts
        return build_fully_connected(pieces)
    d = distance_matrix(pos, pos)
    for simplex in tri.simplices:
        for a in range(3):
            i, j = int(simplex[a]), int(simplex[(a + 1) % 3])
            _add_edge(g, pieces, i, j, d[i, j])
    return g


def build_mst(pieces: list[Piece]) -> nx.Graph:
    full = build_fully_connected(pieces)
    mst = nx.minimum_spanning_tree(full, weight="distance")
    # Preserve node attributes (MST keeps them, but be explicit for safety).
    for node, data in full.nodes(data=True):
        mst.nodes[node].update(data)
    return mst


def build_adaptive(
    pieces: list[Piece],
    score_fn: Optional[Callable[[Piece, Piece], float]] = None,
    prune_quantile: float = 0.5,
    k: int = 8,
) -> nx.Graph:
    """KNN graph pruned by a compatibility score (dynamic edge pruning).

    Starts from a generous KNN graph, scores each edge with ``score_fn``
    (defaults to inverse distance), and drops the weakest quantile — keeping
    the graph focused on plausible assembly relations.
    """
    g = build_knn(pieces, k=k)
    by_id = {p.piece_id: p for p in pieces}
    scores = {}
    for u, v, data in g.edges(data=True):
        if score_fn is not None:
            s = score_fn(by_id[u], by_id[v])
        else:
            s = 1.0 / (1.0 + data["distance"])
        scores[(u, v)] = s
        g.edges[u, v]["score"] = s
    if not scores:
        return g
    threshold = float(np.quantile(list(scores.values()), prune_quantile))
    to_drop = [e for e, s in scores.items() if s < threshold]
    # Never disconnect the graph entirely: keep at least one edge per node.
    for u, v in to_drop:
        if g.degree(u) > 1 and g.degree(v) > 1:
            g.remove_edge(u, v)
    return g


TOPOLOGY_BUILDERS = {
    "fully_connected": build_fully_connected,
    "knn": build_knn,
    "radius": build_radius,
    "delaunay": build_delaunay,
    "mst": build_mst,
    "adaptive": build_adaptive,
}


def build_graph(pieces: list[Piece], topology: str = "knn", **kwargs) -> nx.Graph:
    """Build the piece graph using the configured topology strategy."""
    if topology not in TOPOLOGY_BUILDERS:
        raise ValueError(
            f"Unknown topology '{topology}'. Options: {sorted(TOPOLOGY_BUILDERS)}"
        )
    builder = TOPOLOGY_BUILDERS[topology]
    import inspect

    accepted = inspect.signature(builder).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return builder(pieces, **kwargs)
