"""Supervised training of the Spatial-GNN on synthetic puzzle data.

Trains all three heads jointly:

* **compatibility** — binary cross-entropy on adjacency labels;
* **relative pose** — MSE on (dx, dy) (in POSE_SCALE units) and a cosine
  angular loss on rotation, supervised on positive pairs only;
* **uncertainty** — heteroscedastic regression: the log-variance head is
  trained to predict the (detached) squared compatibility error, so high
  uncertainty marks pairs the model gets wrong.

Run:
    python -m sparc_r.training.train_gnn --scenes 90 --epochs 600
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from sparc_r.graph_reasoning.spatial_gnn import POSE_SCALE, SpatialGNN
from sparc_r.training.dataset import SceneSample, generate_dataset, merge_samples

DEFAULT_CHECKPOINT = Path("models/spatial_gnn.pt")


@dataclass
class TrainResult:
    checkpoint: Path
    history: list[dict] = field(default_factory=list)  # per-epoch metrics

    @property
    def final(self) -> dict:
        return self.history[-1] if self.history else {}


def _losses(model: SpatialGNN, sample: SceneSample) -> dict[str, torch.Tensor]:
    out = model(
        sample.x, sample.pos, sample.edge_index, candidate_edges=sample.cand_edge_index
    )
    labels = sample.labels
    compat = out["compatibility"].clamp(1e-6, 1 - 1e-6)
    # Class-weighted BCE: positives are ~1:3 against sampled negatives.
    weights = labels * 3.0 + (1.0 - labels)
    loss_compat = nn.functional.binary_cross_entropy(compat, labels, weight=weights)

    pos_mask = labels > 0.5
    if pos_mask.any():
        pred = out["pose"][pos_mask]
        tgt = sample.pose_targets[pos_mask]
        loss_xy = nn.functional.mse_loss(pred[:, :2], tgt[:, :2] / POSE_SCALE)
        ang_err = torch.deg2rad(pred[:, 2] - tgt[:, 2])
        loss_rot = (1 - torch.cos(ang_err)).mean()
    else:  # pragma: no cover - scenes always have positives
        loss_xy = loss_rot = torch.zeros((), device=compat.device)

    # Heteroscedastic uncertainty on the compatibility error.
    sq_err = (compat.detach() - labels) ** 2
    log_var = out["log_var"].clamp(-8.0, 8.0)
    loss_unc = (torch.exp(-log_var) * sq_err + log_var).mean()

    total = loss_compat + loss_xy + 0.5 * loss_rot + 0.1 * loss_unc
    return {
        "total": total,
        "compat": loss_compat,
        "xy": loss_xy,
        "rot": loss_rot,
        "unc": loss_unc,
    }


@torch.no_grad()
def evaluate_samples(model: SpatialGNN, samples: list[SceneSample]) -> dict[str, float]:
    """Validation metrics: BCE, accuracy, pose/rotation error on positives."""
    model.eval()
    bce, correct, total = 0.0, 0, 0
    xy_err, rot_err, n_pos = 0.0, 0.0, 0
    for sample in samples:
        out = model(
            sample.x, sample.pos, sample.edge_index,
            candidate_edges=sample.cand_edge_index,
        )
        compat = out["compatibility"].clamp(1e-6, 1 - 1e-6)
        bce += float(
            nn.functional.binary_cross_entropy(compat, sample.labels, reduction="sum")
        )
        correct += int(((compat > 0.5).float() == sample.labels).sum())
        total += len(sample.labels)
        pos_mask = sample.labels > 0.5
        if pos_mask.any():
            pred = out["pose"][pos_mask]
            tgt = sample.pose_targets[pos_mask]
            xy_err += float(
                ((pred[:, :2] * POSE_SCALE - tgt[:, :2]).norm(dim=1)).sum()
            )
            diff = (pred[:, 2] - tgt[:, 2] + 180.0) % 360.0 - 180.0
            rot_err += float(diff.abs().sum())
            n_pos += int(pos_mask.sum())
    return {
        "val_bce": bce / max(total, 1),
        "val_accuracy": correct / max(total, 1),
        "val_xy_error_px": xy_err / max(n_pos, 1),
        "val_rotation_error_deg": rot_err / max(n_pos, 1),
    }


def train(
    n_scenes: int = 90,
    epochs: int = 600,
    lr: float = 5e-3,
    seed: int = 1000,
    val_fraction: float = 0.2,
    hidden_dim: int = 64,
    num_layers: int = 3,
    num_heads: int = 4,
    dropout: float = 0.1,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    augment_rotation: bool = True,
    augment_noise: bool = True,
    styles: tuple[str, ...] = ("gradient_blobs", "gradient", "periodic", "noise"),
    verbose: bool = True,
) -> TrainResult:
    """Generate data, train the Spatial-GNN, save the best checkpoint."""
    torch.manual_seed(seed)
    samples = generate_dataset(
        n_scenes=n_scenes,
        seed=seed,
        augment_rotation=augment_rotation,
        augment_noise=augment_noise,
        styles=styles,
    )
    n_val = max(1, int(len(samples) * val_fraction))
    train_set, val_set = samples[n_val:], samples[:n_val]
    # Scenes are disconnected components, so the whole training set merges
    # into one block-diagonal graph: full-batch steps, far better-conditioned
    # gradients than per-scene mini-steps.
    train_batch = merge_samples(train_set)

    model = SpatialGNN(
        node_dim=train_batch.x.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history: list[dict] = []
    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        losses = _losses(model, train_batch)
        losses["total"].backward()
        opt.step()
        sched.step()

        metrics = evaluate_samples(model, val_set)
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(losses["total"].detach())
        history.append(metrics)
        if metrics["val_bce"] < best_val:
            best_val = metrics["val_bce"]
            model.save_checkpoint(checkpoint)
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(
                f"epoch {epoch:03d} loss={metrics['train_loss']:.4f} "
                f"val_bce={metrics['val_bce']:.4f} "
                f"val_acc={metrics['val_accuracy']:.3f} "
                f"xy={metrics['val_xy_error_px']:.1f}px "
                f"rot={metrics['val_rotation_error_deg']:.1f}deg"
            )

    return TrainResult(checkpoint=checkpoint, history=history)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the SPARC-R Spatial-GNN")
    p.add_argument("--scenes", type=int, default=90)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--no-rotation-augment", action="store_true")
    p.add_argument("--no-noise-augment", action="store_true")
    args = p.parse_args()

    result = train(
        n_scenes=args.scenes,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        checkpoint=args.checkpoint,
        augment_rotation=not args.no_rotation_augment,
        augment_noise=not args.no_noise_augment,
    )
    history_path = args.checkpoint.with_suffix(".history.json")
    history_path.write_text(json.dumps(result.history, indent=2))
    print(f"\nBest checkpoint: {result.checkpoint}")
    print(f"Final: {json.dumps(result.final, indent=2)}")


if __name__ == "__main__":
    main()
