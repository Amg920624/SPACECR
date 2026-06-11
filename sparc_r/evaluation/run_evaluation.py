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
        "## Notes & caveats",
        "",
        "- Configurations A-C share the no-memory limitation by design: they "
        "measure raw scorer quality inside the loop, not a deployable system.",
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

    save_reliability_plot(reliability, args.out / "calibration.png")
    save_training_curve(
        args.checkpoint.with_suffix(".history.json"),
        args.out / "training_curve.png",
    )

    results = {"offline": offline, "online": online}
    (args.out / "evaluation_results.json").write_text(
        json.dumps(results, indent=2, default=float)
    )
    report = write_report(
        offline,
        online,
        args.out,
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
