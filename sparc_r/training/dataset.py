"""Synthetic supervised training dataset for the Spatial-GNN.

From generated puzzle scenes this module produces labeled pair data:

* **positive pairs** — ground-truth adjacent pieces (both directions);
* **negative pairs** — sampled non-adjacent pieces (``neg_ratio`` : 1);
* **true relative poses** — (dx, dy) of A relative to B in the solved frame;
* **rotation labels** — the rotation A must undergo to reach its solved
  orientation. Pieces are *rotation-augmented*: each piece's features are
  presented as a camera would see them at a random multiple of 90°, by
  permuting the per-side color quadrants of the color embedding. Shape
  embeddings (Fourier magnitudes) are rotation-invariant; visual embeddings
  are treated as approximately invariant (documented simplification).
* **edge compatibility labels** — the mating (side_a, side_b) per positive;
* **puzzle-level solution graphs** — a networkx graph of the true assembly.

Output is both tensors (:class:`SceneSample`, for training) and plain
records (:func:`scene_to_records` / :func:`export_jsonl`, for inspection or
external tooling).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import torch

from sparc_r.api.schemas import SIDE_NORMAL_ANGLE, SIDES, Piece
from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.simulation.puzzle_generator import (
    PuzzleScene,
    generate_puzzle,
    true_relative_pose,
)

_ANGLE_TO_SIDE = {v: k for k, v in SIDE_NORMAL_ANGLE.items()}


def rotated_side_order(theta: float) -> list[str]:
    """Canonical side seen at each world side when a piece is rotated by theta.

    ``rotated_side_order(90) == ["left", "top", "right", "bottom"]`` means a
    piece rotated by 90° shows its canonical *left* side at the world *top*.
    """
    order = []
    for world_side in SIDES:
        angle = (SIDE_NORMAL_ANGLE[world_side] - theta) % 360.0
        order.append(_ANGLE_TO_SIDE[angle])
    return order


def rotate_piece_features(piece: Piece, theta: float) -> list[float]:
    """Feature vector of ``piece`` as seen at rotation ``theta`` (deg, ×90).

    Permutes the per-side blocks (color quadrants and edge-type codes) into
    the rotated side order; shape and visual embeddings are
    rotation-invariant(-ish) and pass through unchanged.
    """
    base = np.asarray(piece.feature_vector(), dtype=np.float64)
    n_shape = len(piece.shape_embedding)
    n_color = len(piece.color_embedding)
    n_visual = len(piece.visual_embedding)
    color = base[n_shape : n_shape + n_color].reshape(len(SIDES), -1)
    edges = base[n_shape + n_color + n_visual :]
    canonical_index = {s: i for i, s in enumerate(SIDES)}
    order = [canonical_index[s] for s in rotated_side_order(theta)]
    return (
        list(piece.shape_embedding)
        + color[order].ravel().tolist()
        + list(piece.visual_embedding)
        + edges[order].tolist()
    )


@dataclass
class PairRecord:
    """One labeled ordered pair (A relative to B).

    Pose labels are expressed in **B's presented frame** (the orientation at
    which B's features are observed). This is the only frame identifiable
    from rotation-augmented features — neither piece's canonical frame is
    recoverable from rotation-invariant observations. At inference the
    pipeline normalizes placed pieces to orientation 0, so the presented
    frame coincides with the solved frame.
    """

    scene_id: str
    piece_a: str
    piece_b: str
    label: int                       # 1 = adjacent in the solution
    dx: float = 0.0                  # offset of A from B, in B's presented frame
    dy: float = 0.0
    rotation: float = 0.0            # rotation A needs relative to B's frame
    side_a: Optional[str] = None     # canonical mating sides (positives only)
    side_b: Optional[str] = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class SceneSample:
    """Tensors for one training scene."""

    scene_id: str
    x: torch.Tensor              # (N, F) rotation-augmented node features
    pos: torch.Tensor            # (N, 2) scattered centroids
    edge_index: torch.Tensor     # (2, E) message-passing topology (fully connected)
    cand_edge_index: torch.Tensor  # (2, C) labeled candidate pairs
    labels: torch.Tensor         # (C,) adjacency labels
    pose_targets: torch.Tensor   # (C, 3) dx, dy (px), rotation (deg); positives only
    piece_ids: list[str] = field(default_factory=list)
    records: list[PairRecord] = field(default_factory=list)
    solution: Optional[nx.Graph] = None


def solution_graph(scene: PuzzleScene) -> nx.Graph:
    """Puzzle-level solution graph: nodes = pieces, edges = true matings."""
    g = nx.Graph()
    for p in scene.pieces:
        g.add_node(p.piece_id, grid_pos=scene.grid_positions[p.piece_id], role=p.role.value)
    for pid in scene.grid_positions:
        for side, nb in scene.true_neighbors(pid).items():
            g.add_edge(pid, nb, side=side)
    return g


def scene_to_records(
    scene: PuzzleScene,
    rotations: dict[str, float],
    neg_ratio: float,
    rng: np.random.Generator,
) -> list[PairRecord]:
    """Labeled ordered pair records for one scene (positives + sampled negatives)."""
    scene_id = f"{scene.rows}x{scene.cols}"
    ids = [p.piece_id for p in scene.pieces]
    records: list[PairRecord] = []
    positives: set[tuple[str, str]] = set()

    for pid in ids:
        for _side, nb in scene.true_neighbors(pid).items():
            truth = true_relative_pose(scene, pid, nb)
            assert truth is not None
            side_a, side_b, dx, dy, _rot = truth
            # Express the pose in B's presented (augmented) frame: rotate the
            # canonical offset by theta_b; A's required rotation is relative
            # to B (theta_b - theta_a), the only identifiable quantity.
            theta_a, theta_b = rotations[pid], rotations[nb]
            th = np.radians(theta_b)
            rdx = dx * np.cos(th) - dy * np.sin(th)
            rdy = dx * np.sin(th) + dy * np.cos(th)
            records.append(
                PairRecord(
                    scene_id=scene_id,
                    piece_a=pid,
                    piece_b=nb,
                    label=1,
                    dx=float(round(rdx, 6)),
                    dy=float(round(rdy, 6)),
                    rotation=(theta_b - theta_a) % 360.0,
                    side_a=side_a,
                    side_b=side_b,
                )
            )
            positives.add((pid, nb))

    n_neg = int(round(len(positives) * neg_ratio))
    all_pairs = [
        (a, b) for a in ids for b in ids if a != b and (a, b) not in positives
    ]
    chosen = rng.choice(len(all_pairs), size=min(n_neg, len(all_pairs)), replace=False)
    for idx in chosen:
        a, b = all_pairs[int(idx)]
        records.append(PairRecord(scene_id=scene_id, piece_a=a, piece_b=b, label=0))
    return records


def build_scene_sample(
    scene: PuzzleScene,
    neg_ratio: float = 3.0,
    augment_rotation: bool = True,
    rng: Optional[np.random.Generator] = None,
    color_sigma: float = 0.0,
    edge_flip_prob: float = 0.0,
) -> SceneSample:
    """Encode a scene into training tensors with rotation augmentation.

    ``color_sigma`` / ``edge_flip_prob`` corrupt the observed features with
    simulated detector noise (labels stay clean): noise augmentation teaches
    the model not to trust any single cue absolutely.
    """
    rng = rng or np.random.default_rng(0)
    if color_sigma or edge_flip_prob:
        from sparc_r.perception.noise import apply_perception_noise

        apply_perception_noise(
            scene.pieces,
            color_sigma=color_sigma,
            edge_flip_prob=edge_flip_prob,
            rng=rng,
        )
    encode_pieces(scene.pieces, piece_images=scene.piece_images)
    ids = [p.piece_id for p in scene.pieces]
    index = {pid: i for i, pid in enumerate(ids)}

    rotations = {
        pid: (float(rng.integers(4)) * 90.0 if augment_rotation else 0.0)
        for pid in ids
    }
    x = torch.tensor(
        [rotate_piece_features(p, rotations[p.piece_id]) for p in scene.pieces],
        dtype=torch.float32,
    )
    pos = torch.tensor([p.centroid for p in scene.pieces], dtype=torch.float32)

    n = len(ids)
    src = [i for i in range(n) for j in range(n) if i != j]
    dst = [j for i in range(n) for j in range(n) if i != j]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    records = scene_to_records(scene, rotations, neg_ratio, rng)
    cand = torch.tensor(
        [[index[r.piece_a] for r in records], [index[r.piece_b] for r in records]],
        dtype=torch.long,
    )
    labels = torch.tensor([float(r.label) for r in records])
    pose_targets = torch.tensor(
        [[r.dx, r.dy, r.rotation] for r in records], dtype=torch.float32
    )

    return SceneSample(
        scene_id=f"{scene.rows}x{scene.cols}",
        x=x,
        pos=pos,
        edge_index=edge_index,
        cand_edge_index=cand,
        labels=labels,
        pose_targets=pose_targets,
        piece_ids=ids,
        records=records,
        solution=solution_graph(scene),
    )


def merge_samples(samples: list[SceneSample]) -> SceneSample:
    """Merge scenes into one block-diagonal batch graph (PyG style).

    Scenes stay disconnected (no cross-scene edges), so one full-batch
    forward/backward over the merged graph is equivalent to summing
    per-scene losses — and much faster to train on.
    """
    xs, poss, eis, cands, labels, poses, ids = [], [], [], [], [], [], []
    offset = 0
    for s in samples:
        xs.append(s.x)
        poss.append(s.pos)
        eis.append(s.edge_index + offset)
        cands.append(s.cand_edge_index + offset)
        labels.append(s.labels)
        poses.append(s.pose_targets)
        ids.extend(f"{s.scene_id}/{pid}" for pid in s.piece_ids)
        offset += s.x.shape[0]
    return SceneSample(
        scene_id="merged",
        x=torch.cat(xs),
        pos=torch.cat(poss),
        edge_index=torch.cat(eis, dim=1),
        cand_edge_index=torch.cat(cands, dim=1),
        labels=torch.cat(labels),
        pose_targets=torch.cat(poses),
        piece_ids=ids,
    )


def generate_dataset(
    n_scenes: int = 60,
    sizes: tuple[tuple[int, int], ...] = ((3, 3), (3, 4), (4, 4)),
    seed: int = 1000,
    neg_ratio: float = 3.0,
    augment_rotation: bool = True,
    augment_noise: bool = False,
    styles: tuple[str, ...] = ("gradient_blobs",),
) -> list[SceneSample]:
    """Generate ``n_scenes`` labeled scenes cycling through ``sizes``/``styles``.

    Scene seeds start at ``seed`` so train/eval splits can be kept disjoint
    by seed range. With ``augment_noise``, half the scenes get random
    perception noise (color sigma up to 0.15, edge flips up to 15%).
    """
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n_scenes):
        rows, cols = sizes[i % len(sizes)]
        scene = generate_puzzle(
            rows=rows,
            cols=cols,
            piece_size=80,
            seed=seed + i,
            image_style=styles[i % len(styles)],
        )
        noisy = augment_noise and i % 2 == 1
        samples.append(
            build_scene_sample(
                scene,
                neg_ratio=neg_ratio,
                augment_rotation=augment_rotation,
                rng=rng,
                color_sigma=float(rng.uniform(0.02, 0.15)) if noisy else 0.0,
                edge_flip_prob=float(rng.uniform(0.0, 0.15)) if noisy else 0.0,
            )
        )
    return samples


def export_jsonl(samples: list[SceneSample], path: str | Path) -> None:
    """Write all pair records (plus solution graphs) as JSON lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for sample in samples:
            for rec in sample.records:
                fh.write(json.dumps(rec.to_dict()) + "\n")
            fh.write(
                json.dumps(
                    {
                        "scene_id": sample.scene_id,
                        "solution_edges": [
                            [u, v, d.get("side")]
                            for u, v, d in sample.solution.edges(data=True)
                        ],
                    }
                )
                + "\n"
            )
