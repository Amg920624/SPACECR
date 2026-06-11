"""SPARC-R command-line demo.

Runs the full cognitive loop on a synthetic 2D puzzle:

    Detect → Encode → Relate → Hypothesize → Plan → Simulate → Verify → Learn

Usage:
    python main.py                  # default 4x4 puzzle
    python main.py --rows 5 --cols 5 --seed 7 --steps 60
    python main.py --topology delaunay --gnn
"""

from __future__ import annotations

import argparse

from sparc_r.config import load_config
from sparc_r.pipeline import SparcPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPARC-R assembly reasoning demo")
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--topology", type=str, default=None,
                   help="fully_connected | knn | radius | delaunay | mst | adaptive")
    p.add_argument("--gnn", action="store_true",
                   help="blend (untrained) Spatial-GNN outputs into ranking")
    p.add_argument("--config", type=str, default=None, help="user YAML overrides")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict = {"puzzle": {}, "graph": {}, "gnn": {}, "simulation": {}}
    if args.rows:
        overrides["puzzle"]["rows"] = args.rows
    if args.cols:
        overrides["puzzle"]["cols"] = args.cols
    if args.seed is not None:
        overrides["puzzle"]["seed"] = args.seed
    if args.topology:
        overrides["graph"]["topology"] = args.topology
    if args.gnn:
        overrides["gnn"]["enabled"] = True
    if args.steps:
        overrides["simulation"]["max_steps"] = args.steps

    cfg = load_config(path=args.config, overrides=overrides)
    pipeline = SparcPipeline(cfg)
    scene = pipeline.scene
    print(
        f"SPARC-R | {scene.rows}x{scene.cols} puzzle, "
        f"{len(scene.pieces)} pieces, topology={cfg.graph.topology}, "
        f"gnn={'on' if pipeline.gnn else 'off'}"
    )
    print(f"Anchor piece placed: {sorted(pipeline.environment.placed)}\n")

    results = pipeline.run(verbose=True)

    placed = len(pipeline.environment.placed)
    total = len(scene.pieces)
    successes = sum(1 for r in results if r.outcome and r.outcome.value == "success")
    print(
        f"\nDone: {placed}/{total} pieces placed in {len(results)} steps "
        f"({successes} successful placements, "
        f"{len(results) - successes} corrected by feedback)."
    )
    stats = pipeline.feedback_store.calibration_stats()
    print(
        f"Calibration: mean confidence on success={stats['mean_confidence_on_success']:.2f}, "
        f"on failure={stats['mean_confidence_on_failure']:.2f}"
    )
    if results and results[-1].reasoning.top_hypotheses:
        print("\nLast explanation:")
        print(" ", results[-1].reasoning.explanation)


if __name__ == "__main__":
    main()
