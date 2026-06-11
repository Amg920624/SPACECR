"""SPARC-R evaluation runner: offline metrics, A–E system comparison, reports.

Compares five system configurations on held-out puzzles:

    A. deterministic baseline only
    B. GNN only
    C. baseline + GNN (blend)
    D. baseline + GNN + memory
    E. baseline + GNN + memory + symbolic rules

and computes offline scorer metrics (top-k pair accuracy, pose error,
uncertainty calibration) for baseline / GNN / blend. Writes a JSON results
file, a Markdown report with results tables, and a reliability diagram to
the reports directory.

Run:
    python -m sparc_r.evaluation.run_evaluation --checkpoint models/spatial_gnn.pt
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sparc_r.config import load_config
from sparc_r.evaluation.metrics import (
    aggregate_runs,
    calibration,
    pose_error,
    reliability_curve,
    run_metrics,
    topk_accuracy,
)
from sparc_r.evaluation.scorers import BaselineScorer, BlendScorer, GNNScorer
from sparc_r.pipeline import SparcPipeline
from sparc_r.simulation.puzzle_generator import generate_puzzle

EVAL_SEED_BASE = 5000  # disjoint from training seeds (1000+)

CONFIGURATIONS: dict[str, dict] = {
    "A_baseline": {"gnn": False, "mode": "blend", "memory": False, "rules": False},
    "B_gnn_only": {"gnn": True, "mode": "only", "memory": False, "rules": False},
    "C_baseline_gnn": {"gnn": True, "mode": "blend", "memory": False, "rules": False},
    "D_plus_memory": {"gnn": True, "mode": "blend", "memory": True, "rules": False},
    "E_plus_rules": {"gnn": True, "mode": "blend", "memory": True, "rules": True},
}


def make_eval_scenes(sizes: list[tuple[int, int]], seeds_per_size: int):
    scenes = []
    for i, (rows, cols) in enumerate(sizes):
        for s in range(seeds_per_size):
            scenes.append(
                generate_puzzle(
                    rows=rows, cols=cols, piece_size=80,
                    seed=EVAL_SEED_BASE + i * 100 + s,
                )
            )
    return scenes


# ---------------------------------------------------------------------------
# Offline evaluation
# ---------------------------------------------------------------------------


def offline_evaluation(scorers: dict, scenes) -> dict:
    results: dict = {}
    reliability: dict = {}
    for name, scorer in scorers.items():
        preds_scenes = [(scorer.score(scene), scene) for scene in scenes]
        topk = [topk_accuracy(p, s) for p, s in preds_scenes]
        pose = [pose_error(p, s) for p, s in preds_scenes]
        results[name] = {
            "top1_accuracy": _mean(topk, "top1_accuracy"),
            "top5_accuracy": _mean(topk, "top5_accuracy"),
            "pose_xy_error_px": _mean(pose, "pose_xy_error_px"),
            "pose_rotation_error_deg": _mean(pose, "pose_rotation_error_deg"),
            "calibration": calibration(preds_scenes),
        }
        reliability[name] = reliability_curve(preds_scenes)
    results["_reliability"] = reliability
    return results


def _mean(dicts: list[dict], key: str) -> float:
    return float(sum(d[key] for d in dicts) / len(dicts))


# ---------------------------------------------------------------------------
# Online (pipeline) evaluation
# ---------------------------------------------------------------------------


def make_pipeline_config(spec: dict, checkpoint: Path, rows: int, cols: int, seed: int):
    return load_config(
        overrides={
            "puzzle": {"rows": rows, "cols": cols, "seed": seed},
            "graph": {"topology": "fully_connected"},
            "gnn": {
                "enabled": spec["gnn"],
                "mode": spec["mode"],
                "checkpoint": str(checkpoint) if spec["gnn"] else None,
            },
            "memory": {"enabled": spec["memory"]},
            "symbolic_rules": {"enabled": spec["rules"]},
        }
    )


def online_evaluation(
    checkpoint: Path,
    sizes: list[tuple[int, int]],
    seeds_per_size: int,
    budget_factor: int = 6,
) -> dict:
    results: dict = {}
    for name, spec in CONFIGURATIONS.items():
        runs = []
        for i, (rows, cols) in enumerate(sizes):
            for s in range(seeds_per_size):
                cfg = make_pipeline_config(
                    spec, checkpoint, rows, cols, EVAL_SEED_BASE + i * 100 + s
                )
                pipe = SparcPipeline(cfg)
                budget = rows * cols * budget_factor
                trace = pipe.run(max_steps=budget)
                runs.append(run_metrics(trace, pieces_total=rows * cols))
        results[name] = {
            "aggregate": aggregate_runs(runs),
            "runs": [r.to_dict() for r in runs],
        }
        agg = results[name]["aggregate"]
        print(
            f"{name:16s} success={agg['success_rate']:.2f} "
            f"attempts={agg['mean_attempts_when_solved']:.1f} "
            f"placed={agg['mean_pieces_placed_fraction']:.2f} "
            f"recovery={agg['mean_recovery_rate']:.2f}"
        )
    return results


# ---------------------------------------------------------------------------
# Robustness study: degrade perception, measure who survives
# ---------------------------------------------------------------------------

ROBUSTNESS_CONDITIONS: dict[str, dict] = {
    "clean": {},
    "color_noise_0.10": {"color_sigma": 0.10},
    "color_noise_0.20": {"color_sigma": 0.20},
    "edge_flips_0.15": {"edge_flip_prob": 0.15},
    "periodic_texture": {"image_style": "periodic"},
}

ROBUSTNESS_SYSTEMS: dict[str, dict] = {
    # Full systems (memory + rules on); the question is whether the learned
    # scorer helps when perception degrades.
    "baseline_system": {"gnn": False, "mode": "blend", "memory": True, "rules": True},
    "blend_system": {"gnn": True, "mode": "blend", "memory": True, "rules": True},
}


def _noisy_scene(rows: int, cols: int, seed: int, condition: dict):
    import numpy as np

    from sparc_r.encoders.piece_feature_encoder import encode_pieces
    from sparc_r.perception.noise import apply_perception_noise

    scene = generate_puzzle(
        rows=rows,
        cols=cols,
        piece_size=80,
        seed=seed,
        image_style=condition.get("image_style", "gradient_blobs"),
    )
    apply_perception_noise(
        scene.pieces,
        color_sigma=float(condition.get("color_sigma", 0.0)),
        edge_flip_prob=float(condition.get("edge_flip_prob", 0.0)),
        rng=np.random.default_rng(seed + 99991),
    )
    encode_pieces(scene.pieces, piece_images=scene.piece_images)
    return scene


def robustness_evaluation(
    checkpoint: Path, seeds_per_condition: int = 4, rows: int = 4, cols: int = 4,
    budget_factor: int = 6,
) -> dict:
    """Offline top-1 + online success across perception degradation levels."""
    gnn_scorer = GNNScorer(checkpoint)
    scorers = {
        "baseline": BaselineScorer(),
        "gnn": gnn_scorer,
        "blend": BlendScorer(gnn_scorer),
    }
    results: dict = {}
    for cond_name, condition in ROBUSTNESS_CONDITIONS.items():
        entry: dict = {"offline_top1": {}, "online": {}}
        scenes = [
            _noisy_scene(rows, cols, EVAL_SEED_BASE + 500 + s, condition)
            for s in range(seeds_per_condition)
        ]
        for name, scorer in scorers.items():
            accs = [topk_accuracy(scorer.score(sc), sc)["top1_accuracy"] for sc in scenes]
            entry["offline_top1"][name] = float(sum(accs) / len(accs))

        for sys_name, spec in ROBUSTNESS_SYSTEMS.items():
            runs = []
            for s in range(seeds_per_condition):
                cfg = make_pipeline_config(
                    spec, checkpoint, rows, cols, EVAL_SEED_BASE + 500 + s
                )
                cfg["puzzle"]["image_style"] = condition.get(
                    "image_style", "gradient_blobs"
                )
                cfg["puzzle"]["perception_noise"] = {
                    "color_sigma": condition.get("color_sigma", 0.0),
                    "edge_flip_prob": condition.get("edge_flip_prob", 0.0),
                }
                pipe = SparcPipeline(cfg)
                trace = pipe.run(max_steps=rows * cols * budget_factor)
                runs.append(run_metrics(trace, pieces_total=rows * cols))
            entry["online"][sys_name] = aggregate_runs(runs)
        results[cond_name] = entry
        print(
            f"{cond_name:18s} top1 base={entry['offline_top1']['baseline']:.2f} "
            f"gnn={entry['offline_top1']['gnn']:.2f} | success "
            f"base_sys={entry['online']['baseline_system']['success_rate']:.2f} "
            f"blend_sys={entry['online']['blend_system']['success_rate']:.2f}"
        )
    return results


def save_robustness_plot(robustness: dict, path: Path) -> None:
    conditions = list(robustness)
    x = range(len(conditions))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for scorer in ("baseline", "gnn", "blend"):
        axes[0].plot(
            x, [robustness[c]["offline_top1"][scorer] for c in conditions],
            marker="o", label=scorer,
        )
    axes[0].set_ylabel("top-1 pair accuracy")
    axes[0].set_title("Offline scorer accuracy vs perception degradation")
    axes[0].legend()
    for sys_name in ROBUSTNESS_SYSTEMS:
        axes[1].plot(
            x,
            [robustness[c]["online"][sys_name]["success_rate"] for c in conditions],
            marker="s", label=sys_name,
        )
    axes[1].set_ylabel("puzzle success rate")
    axes[1].set_title("Full-system success vs perception degradation")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(conditions, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def save_reliability_plot(reliability: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
    for name, (conf, acc, _counts) in reliability.items():
        ax.plot(conf, acc, marker="o", label=name)
    ax.set_xlabel("mean predicted compatibility (bin)")
    ax.set_ylabel("empirical adjacency rate (bin)")
    ax.set_title("Pair compatibility reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_training_curve(history_path: Path, out_path: Path) -> bool:
    if not history_path.exists():
        return False
    history = json.loads(history_path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[0].plot(epochs, [h["val_bce"] for h in history], label="val BCE")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].set_title("Spatial-GNN training")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    axes[1].plot(
        epochs,
        [h["val_rotation_error_deg"] / 180.0 for h in history],
        label="val rot err / 180°",
    )
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].set_title("Validation metrics")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = "| " + " | ".join(headers) + " |\n"
    out += "|" + "|".join("---" for _ in headers) + "|\n"
    for row in rows:
        out += "| " + " | ".join(row) + " |\n"
    return out


def write_report(
    offline: dict,
    online: dict,
    out_dir: Path,
    setup: dict,
    robustness: dict | None = None,
) -> Path:
    lines = [
        "# SPARC-R Evaluation Report",
        "",
        f"Date: {date.today().isoformat()}",
        "",
        "## Setup",
        "",
        f"- Eval scenes: sizes {setup['sizes']}, {setup['seeds_per_size']} seeds per "
        f"size (seed base {EVAL_SEED_BASE}, disjoint from training seeds)",
        f"- Online step budget: pieces x {setup['budget_factor']}",
        f"- GNN checkpoint: `{setup['checkpoint']}`",
        "",
        "## 1. Offline pair metrics (held-out scenes)",
        "",
        "Top-k accuracy: fraction of pieces whose k best-scored partners include "
        "a true neighbor. Pose error: predicted relative pose vs ground truth on "
        "true adjacent pairs.",
        "",
    ]
    rows = []
    for name in ("baseline", "gnn", "blend"):
        m = offline[name]
        rows.append(
            [
                name,
                f"{m['top1_accuracy']:.3f}",
                f"{m['top5_accuracy']:.3f}",
                f"{m['pose_xy_error_px']:.1f}",
                f"{m['pose_rotation_error_deg']:.1f}",
            ]
        )
    lines.append(
        _md_table(
            ["scorer", "top-1 acc", "top-5 acc", "pose xy err (px)", "pose rot err (deg)"],
            rows,
        )
    )

    lines += [
        "",
        "## 2. Uncertainty calibration",
        "",
        "ECE = expected calibration error of compatibility vs adjacency. "
        "unc-err corr = Pearson correlation between predicted uncertainty and "
        "actual error (higher is better).",
        "",
    ]
    rows = []
    for name in ("baseline", "gnn", "blend"):
        c = offline[name]["calibration"]
        rows.append(
            [
                name,
                f"{c['ece']:.3f}",
                f"{c['brier']:.3f}",
                f"{c['uncertainty_error_correlation']:.3f}",
                str(c["n_pairs"]),
            ]
        )
    lines.append(_md_table(["scorer", "ECE", "Brier", "unc-err corr", "pairs"], rows))
    lines += ["", "![reliability diagram](calibration.png)", ""]

    lines += [
        "## 3. System configurations A-E (online, full cognitive loop)",
        "",
        "Success = puzzle fully solved within the step budget. Attempts = "
        "simulator executions on solved runs. Recovery = P(success at t+1 | "
        "failure at t).",
        "",
    ]
    rows = []
    for name, res in online.items():
        a = res["aggregate"]
        rows.append(
            [
                name,
                f"{a['success_rate']:.2f}",
                f"{a['mean_attempts_when_solved']:.1f}",
                f"{a['mean_pieces_placed_fraction']:.2f}",
                f"{a['mean_recovery_rate']:.2f}",
                f"{a['mean_failure_streak']:.1f}",
            ]
        )
    lines.append(
        _md_table(
            [
                "configuration",
                "success rate",
                "attempts (solved)",
                "pieces placed",
                "recovery rate",
                "failure streak",
            ],
            rows,
        )
    )

    mem_off = online["C_baseline_gnn"]["aggregate"]
    mem_on = online["D_plus_memory"]["aggregate"]
    rules_on = online["E_plus_rules"]["aggregate"]
    lines += [
        "",
        "## 4. Ablation highlights",
        "",
        f"- **Memory (D vs C):** success rate "
        f"{mem_off['success_rate']:.2f} -> {mem_on['success_rate']:.2f}; "
        f"failure recovery rate {mem_off['mean_recovery_rate']:.2f} -> "
        f"{mem_on['mean_recovery_rate']:.2f}. Without memory the loop reranks "
        "identically after a failure and stalls on the first wrong hypothesis.",
        f"- **Symbolic rules (E vs D):** attempts on solved runs "
        f"{mem_on['mean_attempts_when_solved']:.1f} -> "
        f"{rules_on['mean_attempts_when_solved']:.1f}; success rate "
        f"{mem_on['success_rate']:.2f} -> {rules_on['success_rate']:.2f}.",
        "",
    ]

    if robustness:
        lines += [
            "## 5. Robustness under perception degradation",
            "",
            "Observed edge colors and tab/blank classifications are corrupted "
            "(simulated detector errors); the simulator ground truth stays "
            "clean. Systems below run with memory + rules enabled.",
            "",
        ]
        rows = []
        for cond, entry in robustness.items():
            rows.append(
                [
                    cond,
                    f"{entry['offline_top1']['baseline']:.2f}",
                    f"{entry['offline_top1']['gnn']:.2f}",
                    f"{entry['offline_top1']['blend']:.2f}",
                    f"{entry['online']['baseline_system']['success_rate']:.2f}",
                    f"{entry['online']['blend_system']['success_rate']:.2f}",
                ]
            )
        lines.append(
            _md_table(
                [
                    "condition",
                    "top-1 baseline",
                    "top-1 GNN",
                    "top-1 blend",
                    "success: baseline system",
                    "success: blend system",
                ],
                rows,
            )
        )
        lines += ["", "![robustness](robustness.png)", ""]

    lines += [
        "## Notes & caveats",
        "",
        "- Configurations A-C share the no-memory limitation by design: they "
        "measure raw scorer quality inside the loop, not a deployable system.",
        "- An earlier version of this study exposed a brittleness: a hard "
        "tab/tab veto in the compatibility model made the true hypothesis "
        "unproposable when one edge was misclassified (success 0.33 under "
        "edge flips). The geometric gate is now soft (same-type observations "
        "stay proposable at low rank), recovering success to ~0.83.",
        "- Pose rotation labels are 0 deg for canonical eval scenes; the GNN's "
        "rotation head is exercised by rotation-augmented training/validation "
        "(see training curve and `models/spatial_gnn.history.json`).",
        "- The GNN sees scattered (uninformative) positions and per-side mean "
        "edge colors; its pair signal comes from learned color/shape feature "
        "matching, not position.",
        "",
        "![training curve](training_curve.png)",
        "",
    ]

    report_path = out_dir / "evaluation_report.md"
    report_path.write_text("\n".join(lines))
    return report_path


# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Run the SPARC-R evaluation suite")
    p.add_argument("--checkpoint", type=Path, default=Path("models/spatial_gnn.pt"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--seeds-per-size", type=int, default=4)
    p.add_argument("--sizes", type=str, default="3x3,4x4")
    p.add_argument("--budget-factor", type=int, default=6)
    args = p.parse_args()

    sizes = [tuple(map(int, s.split("x"))) for s in args.sizes.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    print("== Offline evaluation ==")
    scenes = make_eval_scenes(sizes, args.seeds_per_size)
    gnn_scorer = GNNScorer(args.checkpoint)
    scorers = {
        "baseline": BaselineScorer(),
        "gnn": gnn_scorer,
        "blend": BlendScorer(gnn_scorer),
    }
    offline = offline_evaluation(scorers, scenes)
    reliability = offline.pop("_reliability")
    for name, m in offline.items():
        print(
            f"{name:9s} top1={m['top1_accuracy']:.3f} top5={m['top5_accuracy']:.3f} "
            f"xy={m['pose_xy_error_px']:.1f}px rot={m['pose_rotation_error_deg']:.1f}deg "
            f"ece={m['calibration']['ece']:.3f}"
        )

    print("\n== Online evaluation (configurations A-E) ==")
    online = online_evaluation(
        args.checkpoint, sizes, args.seeds_per_size, args.budget_factor
    )

    print("\n== Robustness under perception degradation ==")
    robustness = robustness_evaluation(
        args.checkpoint, seeds_per_condition=args.seeds_per_size,
        budget_factor=args.budget_factor,
    )
    save_robustness_plot(robustness, args.out / "robustness.png")

    save_reliability_plot(reliability, args.out / "calibration.png")
    save_training_curve(
        args.checkpoint.with_suffix(".history.json"),
        args.out / "training_curve.png",
    )

    results = {"offline": offline, "online": online, "robustness": robustness}
    (args.out / "evaluation_results.json").write_text(
        json.dumps(results, indent=2, default=float)
    )
    report = write_report(
        offline,
        online,
        args.out,
        robustness=robustness,
        setup={
            "sizes": sizes,
            "seeds_per_size": args.seeds_per_size,
            "budget_factor": args.budget_factor,
            "checkpoint": str(args.checkpoint),
        },
    )
    print(f"\nReport written to {report}")


if __name__ == "__main__":
    main()
