"""Matplotlib views of hypotheses: scene overview and candidate bar chart."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sparc_r.api.schemas import Hypothesis
from sparc_r.simulation.puzzle_generator import PuzzleScene


def draw_scene(scene: PuzzleScene, placed: set[str], figsize=(7, 6)):
    """Draw piece contours: placed pieces solid green, unplaced gray."""
    fig, ax = plt.subplots(figsize=figsize)
    for piece in scene.pieces:
        xs = [p[0] for p in piece.contour] + [piece.contour[0][0]]
        ys = [p[1] for p in piece.contour] + [piece.contour[0][1]]
        if piece.piece_id in placed:
            ax.fill(xs, ys, color="#a5d6a7", edgecolor="#2e7d32", linewidth=1.5)
        else:
            ax.plot(xs, ys, color="#888888", linewidth=1.0)
        ax.annotate(
            piece.piece_id.split("_")[-1], piece.centroid,
            ha="center", va="center", fontsize=7,
        )
    ax.set_title(f"Scene: {len(placed)}/{len(scene.pieces)} placed")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def draw_hypothesis_scores(hypotheses: list[Hypothesis], figsize=(7, 4)):
    """Horizontal bar chart of final scores with uncertainty whiskers."""
    fig, ax = plt.subplots(figsize=figsize)
    if not hypotheses:
        ax.text(0.5, 0.5, "no hypotheses", ha="center")
        return fig
    labels = [f"{h.piece_a}.{h.side_a}→{h.piece_b}.{h.side_b}" for h in hypotheses]
    scores = [h.final_score for h in hypotheses]
    errors = [h.uncertainty for h in hypotheses]
    y = np.arange(len(labels))[::-1]
    colors = ["#d32f2f" if i == 0 else "#5b9bd5" for i in range(len(labels))]
    ax.barh(y, scores, xerr=errors, color=colors, alpha=0.85, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("final ranking score (whiskers = uncertainty)")
    ax.set_title("Top assembly hypotheses (red = recommended)")
    fig.tight_layout()
    return fig
