"""Matplotlib rendering of the piece relationship graph."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from sparc_r.api.schemas import Hypothesis

ROLE_COLORS = {"corner": "#e4572e", "border": "#f3a712", "interior": "#5b9bd5", "unknown": "#999999"}
STATUS_EDGE = {"placed": "#2e7d32", "locked": "#2e7d32", "unplaced": "#555555"}


def draw_graph(
    graph: nx.Graph,
    highlight: Hypothesis | None = None,
    figsize: tuple[int, int] = (7, 6),
):
    """Draw the spatial graph: nodes at piece centroids, colored by role.

    Placed pieces get a green outline; the highlighted hypothesis edge is
    drawn thick and red. Returns the matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.get_node_attributes(graph, "pos")
    roles = nx.get_node_attributes(graph, "role")
    status = nx.get_node_attributes(graph, "status")

    node_colors = [ROLE_COLORS.get(roles.get(n, "unknown"), "#999") for n in graph.nodes]
    edge_colors = [STATUS_EDGE.get(status.get(n, "unplaced"), "#555") for n in graph.nodes]

    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#bbbbbb", width=0.8)
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color=node_colors, edgecolors=edge_colors,
        linewidths=2.0, node_size=420,
    )
    nx.draw_networkx_labels(
        graph, pos, ax=ax, labels={n: n.split("_")[-1] for n in graph.nodes},
        font_size=8, font_color="white",
    )
    if highlight is not None and graph.has_edge(highlight.piece_a, highlight.piece_b):
        nx.draw_networkx_edges(
            graph, pos, ax=ax, edgelist=[(highlight.piece_a, highlight.piece_b)],
            edge_color="#d32f2f", width=3.0,
        )
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, label=r)
        for r, c in ROLE_COLORS.items() if r != "unknown"
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.set_title("Spatial piece graph (green outline = placed)")
    ax.invert_yaxis()  # image coordinates
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig
