"""Synthetic 2D jigsaw puzzle generator.

Produces a :class:`PuzzleScene`: a grid of jigsaw pieces cut from a smooth
synthetic image, each with tab/blank/flat side geometry, contours, edge color
profiles and scattered start poses. The scene also carries the ground truth
(grid position and neighbor map per piece) used **only** by the simulator to
verify actions — the reasoning pipeline never reads it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sparc_r.api.schemas import (
    OPPOSITE_SIDE,
    SIDES,
    EdgeType,
    Piece,
    PieceStatus,
)

GridPos = tuple[int, int]  # (row, col)

# Direction of each side in grid coordinates (row, col deltas).
SIDE_GRID_DELTA = {"top": (-1, 0), "right": (0, 1), "bottom": (1, 0), "left": (0, -1)}


@dataclass
class PuzzleScene:
    """A generated puzzle: pieces plus the hidden ground truth."""

    pieces: list[Piece]
    rows: int
    cols: int
    piece_size: int
    image: np.ndarray  # full solved-puzzle RGB image (H, W, 3) uint8
    grid_positions: dict[str, GridPos]  # piece_id -> (row, col) ground truth
    scatter_area: tuple[int, int] = (640, 480)
    # piece_id -> RGB crop of the piece in canonical orientation
    piece_images: dict[str, np.ndarray] = field(default_factory=dict)

    def piece_by_id(self, piece_id: str) -> Piece:
        for p in self.pieces:
            if p.piece_id == piece_id:
                return p
        raise KeyError(piece_id)

    def true_neighbors(self, piece_id: str) -> dict[str, str]:
        """Ground-truth ``side -> neighbor piece_id`` map (simulator only)."""
        r, c = self.grid_positions[piece_id]
        pos_to_id = {pos: pid for pid, pos in self.grid_positions.items()}
        out: dict[str, str] = {}
        for side, (dr, dc) in SIDE_GRID_DELTA.items():
            nb = pos_to_id.get((r + dr, c + dc))
            if nb is not None:
                out[side] = nb
        return out


def _make_source_image(
    rows: int, cols: int, piece_size: int, style: str, rng: np.random.Generator
) -> np.ndarray:
    """Smooth colorful image so edge color continuity is informative."""
    h, w = rows * piece_size, cols * piece_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 0.5 + 0.5 * np.sin(2 * math.pi * xx / w + rng.uniform(0, math.pi))
    g = 0.5 + 0.5 * np.sin(2 * math.pi * yy / h + rng.uniform(0, math.pi))
    b = 0.5 + 0.5 * np.sin(2 * math.pi * (xx + yy) / (w + h) + rng.uniform(0, math.pi))
    img = np.stack([r, g, b], axis=-1)
    if style == "gradient_blobs":
        for _ in range(6):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            sigma = rng.uniform(piece_size, 2.5 * piece_size)
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))
            color = rng.uniform(0, 1, size=3)
            img = img * (1 - 0.6 * blob[..., None]) + color * 0.6 * blob[..., None]
    elif style == "noise":
        img = img * 0.5 + rng.uniform(0, 1, size=img.shape) * 0.5
    elif style == "periodic":
        # Texture repeating with the piece period: every boundary looks like
        # every other boundary, so color continuity is deliberately ambiguous.
        px = 2 * math.pi * (xx % piece_size) / piece_size
        py = 2 * math.pi * (yy % piece_size) / piece_size
        img = np.stack(
            [
                0.5 + 0.4 * np.sin(px),
                0.5 + 0.4 * np.sin(py),
                0.5 + 0.4 * np.sin(px + py),
            ],
            axis=-1,
        )
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _assign_edge_types(
    rows: int, cols: int, rng: np.random.Generator
) -> dict[tuple[int, int, str], EdgeType]:
    """Assign consistent tab/blank/flat types to every (row, col, side).

    Internal boundaries get complementary tab/blank pairs; outer boundaries
    are flat.
    """
    edges: dict[tuple[int, int, str], EdgeType] = {}
    for r in range(rows):
        for c in range(cols):
            edges[(r, c, "top")] = EdgeType.FLAT if r == 0 else (
                EdgeType.BLANK if edges[(r - 1, c, "bottom")] == EdgeType.TAB else EdgeType.TAB
            )
            edges[(r, c, "left")] = EdgeType.FLAT if c == 0 else (
                EdgeType.BLANK if edges[(r, c - 1, "right")] == EdgeType.TAB else EdgeType.TAB
            )
            edges[(r, c, "bottom")] = (
                EdgeType.FLAT
                if r == rows - 1
                else (EdgeType.TAB if rng.integers(2) else EdgeType.BLANK)
            )
            edges[(r, c, "right")] = (
                EdgeType.FLAT
                if c == cols - 1
                else (EdgeType.TAB if rng.integers(2) else EdgeType.BLANK)
            )
    return edges


def _side_contour(
    side: str, edge_type: EdgeType, size: float, n_bump: int = 9
) -> list[tuple[float, float]]:
    """Contour points for one side of a piece centered at the origin.

    Points run clockwise (image coords). Tabs bulge outward, blanks dent
    inward, modeled as a half-circle bump of radius ``size * 0.12``.
    """
    half = size / 2.0
    bump_r = size * 0.12
    sign = {"tab": 1.0, "blank": -1.0, "flat": 0.0}[edge_type.value]

    # Build the side along +x from (-half) to (+half) at y = -half (the "top"
    # template), then rotate into place.
    pts: list[tuple[float, float]] = [(-half, -half)]
    if sign != 0.0:
        for i in range(n_bump + 1):
            ang = math.pi * i / n_bump
            x = -bump_r * math.cos(ang)
            y = -half - sign * bump_r * math.sin(ang)
            pts.append((x, y))
    pts.append((half, -half))

    rot = {"top": 0.0, "right": 90.0, "bottom": 180.0, "left": 270.0}[side]
    th = math.radians(rot)
    cos_t, sin_t = math.cos(th), math.sin(th)
    return [(x * cos_t - y * sin_t, x * sin_t + y * cos_t) for x, y in pts]


def build_piece_contour(
    edge_types: dict[str, EdgeType], size: float
) -> list[tuple[float, float]]:
    """Full clockwise contour of a piece (centered at origin)."""
    contour: list[tuple[float, float]] = []
    for side in ("top", "right", "bottom", "left"):
        seg = _side_contour(side, edge_types[side], size)
        contour.extend(seg[:-1])  # avoid duplicating corner points
    return contour


def _edge_color_profile(
    image: np.ndarray,
    r: int,
    c: int,
    side: str,
    piece_size: int,
    n_samples: int,
    inset: int = 3,
) -> list[list[float]]:
    """Sample RGB colors along one side, slightly inside the piece."""
    y0, x0 = r * piece_size, c * piece_size
    ts = np.linspace(0.1, 0.9, n_samples)
    samples = []
    for t in ts:
        if side == "top":
            x, y = x0 + t * piece_size, y0 + inset
        elif side == "bottom":
            x, y = x0 + t * piece_size, y0 + piece_size - 1 - inset
        elif side == "left":
            x, y = x0 + inset, y0 + t * piece_size
        else:  # right
            x, y = x0 + piece_size - 1 - inset, y0 + t * piece_size
        samples.append((image[int(y), int(x)] / 255.0).tolist())
    return samples


def generate_puzzle(
    rows: int = 4,
    cols: int = 4,
    piece_size: int = 80,
    seed: int = 42,
    image_style: str = "gradient_blobs",
    scatter_area: tuple[int, int] = (640, 480),
    edge_profile_samples: int = 16,
    scatter: bool = True,
) -> PuzzleScene:
    """Generate a synthetic jigsaw puzzle scene.

    Pieces are scattered at random poses (if ``scatter``) and marked
    ``unplaced``; the solved layout is retained as hidden ground truth.
    """
    rng = np.random.default_rng(seed)
    image = _make_source_image(rows, cols, piece_size, image_style, rng)
    edge_map = _assign_edge_types(rows, cols, rng)

    pieces: list[Piece] = []
    grid_positions: dict[str, GridPos] = {}
    piece_images: dict[str, np.ndarray] = {}

    for r in range(rows):
        for c in range(cols):
            pid = f"P_{r * cols + c:03d}"
            edge_types = {side: edge_map[(r, c, side)] for side in SIDES}
            contour_local = build_piece_contour(edge_types, float(piece_size))

            if scatter:
                cx = float(rng.uniform(piece_size, scatter_area[0] - piece_size))
                cy = float(rng.uniform(piece_size, scatter_area[1] - piece_size))
                orientation = float(rng.choice([0.0, 90.0, 180.0, 270.0]))
            else:
                cx = (c + 0.5) * piece_size
                cy = (r + 0.5) * piece_size
                orientation = 0.0

            contour = [(x + cx, y + cy) for x, y in contour_local]
            xs = [p[0] for p in contour]
            ys = [p[1] for p in contour]
            bbox = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

            profiles = {
                side: _edge_color_profile(
                    image, r, c, side, piece_size, edge_profile_samples
                )
                for side in SIDES
            }

            piece = Piece(
                piece_id=pid,
                centroid=(cx, cy),
                orientation=orientation,
                contour=contour,
                bbox=bbox,
                edge_features=edge_types,
                edge_color_profiles=profiles,
                status=PieceStatus.UNPLACED,
            )
            pieces.append(piece)
            grid_positions[pid] = (r, c)
            y0, x0 = r * piece_size, c * piece_size
            piece_images[pid] = image[y0 : y0 + piece_size, x0 : x0 + piece_size].copy()

    return PuzzleScene(
        pieces=pieces,
        rows=rows,
        cols=cols,
        piece_size=piece_size,
        image=image,
        grid_positions=grid_positions,
        scatter_area=scatter_area,
        piece_images=piece_images,
    )


def true_relative_pose(
    scene: PuzzleScene, piece_a: str, piece_b: str
) -> tuple[str, str, float, float, float] | None:
    """If A and B are ground-truth neighbors, return (side_a, side_b, dx, dy, rot).

    ``side_b`` is the side of B that A attaches to; correct rotation is always
    0 in the solved frame. Returns None when the pieces are not adjacent.
    """
    ra, ca = scene.grid_positions[piece_a]
    rb, cb = scene.grid_positions[piece_b]
    for side, (dr, dc) in SIDE_GRID_DELTA.items():
        if (rb + dr, cb + dc) == (ra, ca):
            dx = dc * scene.piece_size
            dy = dr * scene.piece_size
            return OPPOSITE_SIDE[side], side, float(dx), float(dy), 0.0
    return None
