"""SPARC-R pipeline: orchestrates the cognitive loop.

    Detect → Encode → Relate → Hypothesize → Plan → Act/Simulate
           → Verify → Learn (→ repeat)

The :class:`SparcPipeline` owns all subsystems and exposes two entry points:
``reason()`` (one perception+reasoning pass producing ranked hypotheses and
a planned action) and ``act()`` (execute the action, collect feedback,
update memory). ``run()`` loops them until solved or step budget exhausted.

Both the CLI (``main.py``) and the Streamlit dashboard drive this class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sparc_r.api.schemas import (
    FeedbackOutcome,
    Hypothesis,
    HypothesisMemoryRecord,
    ReasoningOutput,
)
from sparc_r.config import Config, load_config
from sparc_r.encoders.piece_feature_encoder import encode_pieces
from sparc_r.feedback.feedback_processor import FeedbackProcessor
from sparc_r.feedback.learning_update import ConfidenceCalibrator
from sparc_r.graph_reasoning.graph_builder import build_graph
from sparc_r.memory.feedback_store import FeedbackStore
from sparc_r.memory.hypothesis_memory import HypothesisMemory
from sparc_r.memory.spatial_memory import SpatialMemory
from sparc_r.planning.action_planner import ActionPlanner
from sparc_r.planning.hypothesis_generator import HypothesisGenerator
from sparc_r.simulation.action_simulator import ActionSimulator
from sparc_r.simulation.puzzle_environment import PuzzleEnvironment
from sparc_r.simulation.puzzle_generator import PuzzleScene, generate_puzzle


@dataclass
class StepResult:
    """Everything that happened in one full cognitive-loop iteration."""

    reasoning: ReasoningOutput
    outcome: Optional[FeedbackOutcome] = None
    failure_reason: Optional[str] = None
    memory_record: Optional[HypothesisMemoryRecord] = None
    solved: bool = False


class SparcPipeline:
    """End-to-end SPARC-R system over a synthetic 2D puzzle scene."""

    def __init__(
        self, cfg: Optional[Config] = None, scene: Optional[PuzzleScene] = None
    ) -> None:
        self.cfg = cfg or load_config()
        pz = self.cfg.puzzle
        self.scene = scene or generate_puzzle(
            rows=int(pz.rows),
            cols=int(pz.cols),
            piece_size=int(pz.piece_size),
            seed=int(pz.seed),
            image_style=str(pz.image_style),
            scatter_area=tuple(pz.scatter_area),
            edge_profile_samples=int(self.cfg.encoders.edge_profile_samples),
        )

        # Simulated detector errors corrupt the *observations* before
        # encoding; the environment's ground truth stays clean.
        noise = pz.get("perception_noise") or {}
        if float(noise.get("color_sigma", 0)) or float(noise.get("edge_flip_prob", 0)):
            import numpy as np

            from sparc_r.perception.noise import apply_perception_noise

            apply_perception_noise(
                self.scene.pieces,
                color_sigma=float(noise.get("color_sigma", 0)),
                edge_flip_prob=float(noise.get("edge_flip_prob", 0)),
                rng=np.random.default_rng(int(pz.seed) + 99991),
            )

        enc = self.cfg.encoders
        encode_pieces(
            self.scene.pieces,
            piece_images=self.scene.piece_images,
            shape_dim=int(enc.shape_dim),
            color_dim=int(enc.color_dim),
            visual_dim=int(enc.visual_dim),
        )

        persist_dir = self.cfg.memory.get("persist_dir")
        self.spatial_memory = SpatialMemory(self.scene.pieces)
        self.hypothesis_memory = HypothesisMemory(
            persist_path=f"{persist_dir}/hypotheses.json" if persist_dir else None
        )
        self.feedback_store = FeedbackStore(
            persist_path=f"{persist_dir}/feedback.json" if persist_dir else None
        )
        self.feedback_processor = FeedbackProcessor(
            self.hypothesis_memory, self.spatial_memory, self.feedback_store, self.cfg
        )
        self.calibrator = ConfidenceCalibrator()
        self.generator = HypothesisGenerator(
            self.cfg,
            self.hypothesis_memory,
            self.spatial_memory,
            piece_size=float(pz.piece_size),
        )
        self.planner = ActionPlanner(self.spatial_memory)
        self.environment = PuzzleEnvironment(
            self.scene, snap_tolerance=float(self.cfg.simulation.snap_tolerance)
        )
        self.simulator = ActionSimulator(self.environment)

        self.gnn = None
        if bool(self.cfg.gnn.enabled):
            self._init_gnn()

        # Seed an anchor piece so there is something to attach to.
        anchor = self.environment.seed_first_piece()
        self.spatial_memory.pieces[anchor].status = (
            self.scene.piece_by_id(anchor).status
        )
        self.last_graph = None

    # ------------------------------------------------------------------
    def _init_gnn(self) -> None:
        """Lazy import keeps torch optional for baseline-only runs."""
        from sparc_r.graph_reasoning.spatial_gnn import SpatialGNN

        g = self.cfg.gnn
        checkpoint = g.get("checkpoint")
        if checkpoint:
            self.gnn = SpatialGNN.load_checkpoint(
                checkpoint,
                hidden_dim=int(g.hidden_dim),
                num_layers=int(g.num_layers),
                num_heads=int(g.num_heads),
                dropout=float(g.dropout),
            )
        else:
            node_dim = len(self.scene.pieces[0].feature_vector())
            self.gnn = SpatialGNN(
                node_dim=node_dim,
                hidden_dim=int(g.hidden_dim),
                num_layers=int(g.num_layers),
                num_heads=int(g.num_heads),
                dropout=float(g.dropout),
            )
        self.gnn.eval()

    # ------------------------------------------------------------------
    def reason(self) -> ReasoningOutput:
        """One reasoning pass: relate → hypothesize → plan."""
        gcfg = self.cfg.graph
        graph = build_graph(
            self.scene.pieces,
            topology=str(gcfg.topology),
            k=int(gcfg.knn_k),
            radius=float(gcfg.radius),
            prune_quantile=float(gcfg.adaptive_prune_quantile),
        )
        self.last_graph = graph

        attention, gnn_predictions = {}, {}
        if self.gnn is not None:
            from sparc_r.graph_reasoning.spatial_gnn import (
                gnn_edge_outputs,
                gnn_pair_predictions,
            )

            attention, _compat, _unc = gnn_edge_outputs(
                self.gnn, self.scene.pieces, graph
            )
            # Score exactly the candidate pairs the generator will consider:
            # every unplaced piece against every placed anchor.
            placed = self.spatial_memory.placed_ids()
            unplaced = self.spatial_memory.unplaced_ids()
            anchors = placed if placed else set(self.spatial_memory.pieces)
            pairs = [
                (a, b)
                for a in sorted(unplaced)
                for b in sorted(anchors)
                if a != b
            ]
            gnn_predictions = gnn_pair_predictions(
                self.gnn, self.scene.pieces, graph, pairs
            )

        hypotheses = self.generator.generate(
            graph, attention_scores=attention, gnn_predictions=gnn_predictions
        )

        # Recalibrate confidence with what feedback has taught us so far.
        self.calibrator.fit(self.feedback_store)
        if self.calibrator.fitted:
            for h in hypotheses:
                h.compatibility_score = self.calibrator.apply(h.compatibility_score)

        action = self.planner.plan(hypotheses[0] if hypotheses else None)
        explanation = self._explain(hypotheses[0]) if hypotheses else (
            "No admissible hypotheses: all pieces placed or no compatible pairs."
        )
        return ReasoningOutput(
            next_action=action,
            top_hypotheses=hypotheses,
            explanation=explanation,
        )

    def act(self, reasoning: ReasoningOutput) -> StepResult:
        """Execute the planned action in simulation, verify, and learn."""
        if reasoning.next_action is None or not reasoning.top_hypotheses:
            return StepResult(reasoning=reasoning, solved=self.environment.solved)
        hyp = reasoning.top_hypotheses[0]
        result = self.simulator.execute(reasoning.next_action, hyp)
        record = self.apply_feedback(hyp, result.outcome, result.failure_reason)
        reasoning.memory_updates.append(record)
        return StepResult(
            reasoning=reasoning,
            outcome=result.outcome,
            failure_reason=result.failure_reason,
            memory_record=record,
            solved=self.environment.solved,
        )

    def apply_feedback(
        self,
        hypothesis: Hypothesis,
        outcome: FeedbackOutcome,
        failure_reason: Optional[str] = None,
        source: str = "simulator",
    ) -> HypothesisMemoryRecord:
        """Route feedback (simulator or human) into all memory subsystems."""
        return self.feedback_processor.process(
            hypothesis, outcome, failure_reason=failure_reason, source=source
        )

    def step(self) -> StepResult:
        """One full cognitive-loop iteration."""
        return self.act(self.reason())

    def run(self, max_steps: Optional[int] = None, verbose: bool = False) -> list[StepResult]:
        """Loop until the puzzle is solved or the step budget runs out."""
        budget = max_steps or int(self.cfg.simulation.max_steps)
        results: list[StepResult] = []
        for i in range(budget):
            result = self.step()
            results.append(result)
            if verbose:
                self._print_step(i, result)
            if result.solved or result.reasoning.next_action is None:
                break
        return results

    # ------------------------------------------------------------------
    def _explain(self, hyp: Hypothesis) -> str:
        return (
            f"{hyp.piece_a} is recommended because its {hyp.side_a} edge geometry "
            f"and color profile are highly compatible with the {hyp.side_b} edge "
            f"of {hyp.piece_b} "
            f"(compatibility {hyp.compatibility_score:.2f}, "
            f"uncertainty {hyp.uncertainty:.2f}). "
            f"Factors: {'; '.join(hyp.reasoning[:4])}."
        )

    @staticmethod
    def _print_step(i: int, result: StepResult) -> None:
        r = result.reasoning
        if r.next_action is None:
            print(f"[{i:02d}] no action available")
            return
        h = r.top_hypotheses[0]
        status = result.outcome.value if result.outcome else "-"
        extra = f" ({result.failure_reason})" if result.failure_reason else ""
        print(
            f"[{i:02d}] {h.piece_a}.{h.side_a} -> {h.piece_b}.{h.side_b} "
            f"rot={h.relative_pose.rotation:.0f} score={h.final_score:.2f} "
            f"conf={h.compatibility_score:.2f} unc={h.uncertainty:.2f} "
            f"=> {status}{extra}"
        )
