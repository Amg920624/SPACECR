# SPARC-R — Spatial Planning and Relational Cognition for Robotics

A modular **Assembly Hypothesis Engine**: a research prototype that detects
parts, represents them as graph nodes, reasons about spatial/visual/geometric
compatibility, generates ranked assembly hypotheses, explains its decisions,
receives feedback, remembers failed attempts, and improves its future
recommendations.

> We are not teaching a robot to solve puzzles. We are teaching a robot to
> build and update a **spatial theory of how parts fit together**.

The Stage 1 environment is a synthetic 2D jigsaw puzzle, but every interface
is designed to scale toward real perception, human-in-the-loop assembly, and
6D robotic manipulation (see [Roadmap](#roadmap)).

---

## The cognitive loop

```
Detect → Encode → Relate → Hypothesize → Plan → Act/Simulate → Verify → Learn
```

One iteration of `SparcPipeline.step()`:

1. **Detect** — pieces come from the synthetic generator (or from
   `perception/piece_detector.py` re-detecting them in a rendered camera-style
   image).
2. **Encode** — each piece gets shape (Fourier descriptors), color (edge
   color profiles) and visual embeddings (`encoders/`).
3. **Relate** — pieces become nodes of a spatial graph
   (`graph_reasoning/graph_builder.py`: fully connected / KNN / radius /
   Delaunay / MST / adaptive pruning).
4. **Hypothesize** — for every unplaced piece × placed anchor, the
   compatibility model scores admissible edge matings (tab↔blank
   complementarity, color continuity, shape statistics); the hypothesis
   generator enriches them with memory penalties, symbolic-rule bonuses and
   explanations, then ranks them (`planning/`).
5. **Plan** — the top hypothesis becomes a concrete `simulate_place` action
   with a target pose (`planning/action_planner.py`).
6. **Act / Verify** — the simulator executes it against the hidden ground
   truth, returning success or a *typed failure reason*
   (`simulation/puzzle_environment.py`).
7. **Learn** — feedback updates hypothesis memory (confidence decay,
   failed-pair blocking), spatial memory (confirmed subassemblies, occupied
   sides) and confidence calibration (`feedback/`, `memory/`).

### What makes this cognitive rather than a puzzle solver

* generates and **ranks alternatives** instead of computing one answer;
* **explains** every recommendation (each score term is itemized);
* **remembers failures** — a (pair, rotation) that failed is penalized, and a
  pair proven impossible is never proposed again;
* **updates beliefs** — confidence is decayed on failure and recalibrated
  from the observed success/failure statistics;
* **estimates uncertainty** and prefers low-uncertainty actions;
* **preserves subassemblies** — confirmed joins are tracked with union-find
  and extending them earns a symbolic bonus.

## Architecture

```
Camera/Image/Input Data
        ↓
Perception Module          sparc_r/perception/      detector, contour analysis, scene loader
        ↓
Piece Encoder              sparc_r/encoders/        shape / color / visual embeddings
        ↓
Spatial Graph Memory       sparc_r/memory/          spatial, hypothesis, feedback stores
        ↓
Spatial-GNN Reasoning Core sparc_r/graph_reasoning/ graph builder, GNN, attention, uncertainty
        ↓
Hypothesis Generator       sparc_r/planning/        candidates + symbolic rules + ranking
        ↓
Action Planner             sparc_r/planning/        hypothesis → executable action
        ↓
Feedback Loop              sparc_r/feedback/        outcome processing, calibration
        ↓
Memory Update              sparc_r/memory/          belief updates, failed-pair blocking
        ↓
Visualization Dashboard    sparc_r/visualization/   Streamlit UI, graph & hypothesis views
```

`sparc_r/pipeline.py` orchestrates the loop; `sparc_r/api/` holds the shared
Pydantic schemas (the wire format) and an optional FastAPI server.

## Quick start

```bash
pip install -r requirements.txt

# CLI demo: watch the full cognitive loop solve a puzzle
python main.py --rows 4 --cols 4
python main.py --rows 5 --cols 5 --topology delaunay --gnn

# Interactive dashboard (recommended)
streamlit run sparc_r/visualization/dashboard.py

# Optional HTTP API
uvicorn sparc_r.api.server:app --reload

# Tests (65 unit + end-to-end)
python -m pytest sparc_r/tests
```

Example CLI output:

```
[06] P_001.left -> P_000.right rot=0 score=3.14 conf=1.00 unc=0.00 => success
[08] P_006.top -> P_001.bottom rot=0 score=3.59 conf=0.62 unc=0.04 => failed (pieces_not_adjacent)
...
Done: 9/9 pieces placed in 19 steps (8 successful placements, 11 corrected by feedback).
```

The dashboard shows the rendered scene, the spatial graph, the ranked
hypothesis table with per-term reasoning, confidence/uncertainty, the
recommended next action with its explanation, human feedback buttons
(correct / incorrect / uncertain), and the full memory/history tables.

## Hypothesis ranking

```
final_score =
    w_visual      * visual_compatibility
  + w_shape       * shape_compatibility
  + w_attention   * graph_attention_score
  + w_symbolic    * symbolic_rule_bonus
  + w_memory      * memory_bonus
  - w_uncertainty * uncertainty_penalty
  - w_failed      * failed_attempt_penalty
```

All weights, graph topology, symbolic-rule bonuses, memory penalties and GNN
sizes live in [`sparc_r/configs/default.yaml`](sparc_r/configs/default.yaml).

Symbolic rules (in `planning/symbolic_rules.py`): corners first, borders
before interior, avoid repeated failed attempts (soft penalty + hard block),
prioritize low-uncertainty actions, prefer visually continuous regions,
preserve and grow confirmed subassemblies.

## Spatial-GNN reasoning core

`graph_reasoning/spatial_gnn.py` implements a PyTorch / PyTorch-Geometric
network with:

* multi-head spatial attention message passing (relative-position-conditioned
  attention; weights exposed for explainability);
* per-edge heads for **compatibility** ([0, 1]), **relative pose**
  (dx, dy, rotation — rotation predicted as sin/cos), and **aleatoric
  uncertainty** (learned log-variance);
* MC-dropout epistemic uncertainty (`graph_reasoning/uncertainty.py`);
* native variable-piece-count support and batching (PyG `edge_index` +
  `batch`), plus a masked dense-batch entry point;
* a minimal supervised `fit` loop with gradient accumulation, and checkpoint
  save/load.

A **trained checkpoint** ships at `models/spatial_gnn.pt` (trained on 90
synthetic scenes with rotation augmentation; see Training & evaluation
below). The pipeline still defaults to the baseline scorer
(`gnn.enabled: false`); set `gnn.enabled: true` with
`gnn.checkpoint: models/spatial_gnn.pt` and `gnn.mode: blend|only` to use it.

**Pose convention (important):** the GNN predicts the pose of A *in B's
presented frame* — the only frame identifiable from rotation-augmented
features. Since the pipeline normalizes placed pieces to orientation 0, this
coincides with the solved frame at inference time.

## Training & evaluation

```bash
# Generate synthetic supervised data and train the Spatial-GNN
python -m sparc_r.training.train_gnn --scenes 90 --epochs 600

# Run the full evaluation suite (offline metrics + A-E system comparison)
python -m sparc_r.evaluation.run_evaluation --checkpoint models/spatial_gnn.pt
```

The training set (`sparc_r/training/dataset.py`) contains positive/negative
piece pairs, true relative poses, rotation labels (via per-piece rotation
augmentation that permutes side-color quadrants), edge compatibility labels
and puzzle-level solution graphs; `export_jsonl` dumps it for external use.

The evaluation suite (`sparc_r/evaluation/`) measures: top-1/top-5 pair
compatibility accuracy, relative pose error, attempts-to-solve, success rate
with memory and symbolic rules ablated, uncertainty calibration (ECE, Brier,
uncertainty–error correlation), and failure recovery. Reports land in
[`reports/`](reports/evaluation_report.md). Headline results (held-out
3x3–5x5 scenes, 6 seeds per size):

| configuration | success rate | recovery after failure | mean failure streak |
|---|---|---|---|
| A. baseline only | 0.94 | 0.00 | 2.8 |
| B. GNN only | 0.33 | 0.00 | 71.1 |
| C. baseline + GNN | 0.78 | 0.00 | 20.8 |
| D. + memory | **1.00** | 0.88 | 0.3 |
| E. + memory + symbolic rules | **1.00** | **1.00** | 0.4 |

Offline, the trained GNN reaches 0.970 top-1 pair accuracy with by far the
best calibration (ECE 0.066 vs 0.753 for the baseline) and a positive
uncertainty–error correlation — while the deterministic baseline has the
best raw top-1 (0.994) but wildly overconfident scores. Memory is what
turns a good scorer into a system that finishes: without it the loop reranks
identically after a failure and stalls.

### Robustness under perception degradation

Clean synthetic scenes flatter the baseline: smooth gradients make color
continuity nearly perfect evidence. The evaluation therefore also degrades
the *observations* (`sparc_r/perception/noise.py`: Gaussian noise on edge
color profiles, tab/blank misclassification) and uses deliberately ambiguous
textures (`image_style: periodic`), while the simulator ground truth stays
clean — exactly like detector errors in a physical cell:

| condition | top-1 baseline | top-1 GNN | success: baseline system | success: blend system |
|---|---|---|---|---|
| clean | 1.00 | 0.93 | 1.00 | 1.00 |
| color noise σ=0.10 | 0.52 | **0.77** | 0.67 | **0.83** |
| color noise σ=0.20 | 0.26 | **0.60** | 0.33 | 0.33 |
| edge flips 15% | 0.99 | 0.92 | 0.83 | 0.83 |
| periodic texture | 0.20 | **0.44** | 0.33 | **0.67** |

The noise-augmented GNN degrades far more gracefully than the handcrafted
baseline, and the blend system doubles success on ambiguous textures. This
study also exposed (and fixed) a real brittleness: a hard tab/tab veto in
the compatibility model made the true hypothesis *unproposable* when one
edge was misclassified — the geometric gate is now soft, recovering
edge-flip success from 0.33 to 0.83.

## Data schemas

Piece (input) and recommendation (output) objects follow the JSON schemas in
[`sparc_r/api/schemas.py`](sparc_r/api/schemas.py) — e.g. a memory record:

```json
{
  "hypothesis_id": "H_00045",
  "piece_a": "P_014", "piece_b": "P_032",
  "rotation_tested": 90, "result": "failed",
  "failure_reason": "edge_mismatch",
  "previous_confidence": 0.76, "updated_confidence": 0.19
}
```

Feedback outcomes: `success`, `failed`, `uncertain`, `partial_match`,
`physically_impossible`, `visually_plausible_geometrically_wrong` — each with
its own confidence-update behavior.

## Documented assumptions (Stage 1)

* Pieces are square-core jigsaw pieces on a grid; rotations are multiples of
  90° and the solved frame has rotation 0.
* Edge color profiles are sampled in the solved frame, so mating profiles
  align index-to-index.
* The simulator's ground truth stands in for physics + a human verifier; the
  reasoning pipeline never reads it.
* The pixel-level detector (`piece_detector.py`) is validated on clean
  synthetic renders; the default pipeline path loads pieces directly from the
  generator so reasoning quality is decoupled from detector quality.

## Roadmap

| Stage | Scope | What changes |
|-------|-------|--------------|
| **1 — 2D digital puzzle reasoning** (this MVP) | pure simulation | — |
| **2 — real table + overhead camera** | detect real pieces from RGB | swap `detect_pieces` segmentation for learned/depth-assisted segmentation; replace `visual_encoder` placeholder with a CNN/ViT; train the Spatial-GNN on generated + captured data |
| **3 — human-in-the-loop assistant** | system recommends, human acts | dashboard feedback buttons become the primary verifier; calibration (already implemented) becomes load-bearing |
| **4 — robotic arm integration** | pick-and-place | `ActionPlanner.to_robot_action` (already stubbed: grasp/place poses, force limit, retry strategy) implemented against a real/simulated arm; `ActionSimulator` swapped for a robot executor behind the same interface |
| **5 — 3D/6D assembly reasoning** | full poses | `RelativePose` grows to (x, y, z, roll, pitch, yaw); side-based mating generalizes to mating *surfaces*; GNN positional encoding moves from 2D offsets to SE(3)-aware features |
| **6 — industrial assembly** | brackets, clips, panels, connectors | edge types (tab/blank/flat) generalize to connector types (snap, screw boss, slot); symbolic rules become assembly-sequence constraints; memory schema is already connector-agnostic |

The schemas are the stable contract across stages: perception, reasoning and
planning only communicate through `Piece`, `Hypothesis`, `PlannedAction` and
`FeedbackRecord`.

## Project structure

```
sparc_r/
    api/            schemas.py (shared Pydantic models), server.py (FastAPI)
    perception/     piece_detector.py, contour_extractor.py, synthetic_scene_loader.py
    encoders/       shape_encoder.py, color_encoder.py, visual_encoder.py, piece_feature_encoder.py
    graph_reasoning/ graph_builder.py, spatial_gnn.py, attention_layers.py,
                     uncertainty.py, compatibility_model.py
    memory/         spatial_memory.py, hypothesis_memory.py, feedback_store.py
    planning/       hypothesis_generator.py, action_planner.py, symbolic_rules.py, ranking.py
    simulation/     puzzle_generator.py, puzzle_environment.py, action_simulator.py
    feedback/       feedback_processor.py, learning_update.py
    training/       dataset.py (labeled pairs/poses/graphs), train_gnn.py
    evaluation/     metrics.py, scorers.py, run_evaluation.py (A-E comparison)
    visualization/  dashboard.py (Streamlit), graph_viewer.py, hypothesis_viewer.py
    tests/          unit tests per module + test_e2e.py (full loop)
    configs/        default.yaml
    config.py       YAML loader with deep-merge overrides
    pipeline.py     cognitive-loop orchestrator
main.py             CLI demo
```
