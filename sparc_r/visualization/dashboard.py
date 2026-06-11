"""SPARC-R Streamlit dashboard.

Run with:
    streamlit run sparc_r/visualization/dashboard.py

Lets a non-technical user generate a puzzle, watch the system reason
(graph, ranked hypotheses, confidence/uncertainty, explanation), step the
simulation, and give human feedback that updates the system's memory.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from sparc_r.api.schemas import FeedbackOutcome
from sparc_r.config import load_config
from sparc_r.perception.synthetic_scene_loader import render_scene_image
from sparc_r.pipeline import SparcPipeline
from sparc_r.visualization.graph_viewer import draw_graph
from sparc_r.visualization.hypothesis_viewer import draw_hypothesis_scores, draw_scene

st.set_page_config(page_title="SPARC-R", layout="wide")


# ---------------------------------------------------------------------------
TRAINED_CHECKPOINT = Path("models/spatial_gnn.pt")


def make_pipeline(
    rows: int,
    cols: int,
    seed: int,
    topology: str,
    use_gnn: bool,
    image_style: str = "gradient_blobs",
    color_sigma: float = 0.0,
    edge_flip_prob: float = 0.0,
) -> SparcPipeline:
    checkpoint = str(TRAINED_CHECKPOINT) if TRAINED_CHECKPOINT.exists() else None
    cfg = load_config(
        overrides={
            "puzzle": {
                "rows": rows,
                "cols": cols,
                "seed": seed,
                "image_style": image_style,
                "perception_noise": {
                    "color_sigma": color_sigma,
                    "edge_flip_prob": edge_flip_prob,
                },
            },
            "graph": {"topology": topology},
            "gnn": {"enabled": use_gnn, "mode": "blend", "checkpoint": checkpoint},
        }
    )
    return SparcPipeline(cfg)


# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("SPARC-R")
    st.caption("Spatial Planning and Relational Cognition for Robotics")
    rows = st.slider("Rows", 2, 8, 4)
    cols = st.slider("Cols", 2, 8, 4)
    seed = st.number_input("Seed", value=42, step=1)
    topology = st.selectbox(
        "Graph topology",
        ["knn", "fully_connected", "radius", "delaunay", "mst", "adaptive"],
    )
    gnn_available = TRAINED_CHECKPOINT.exists()
    use_gnn = st.checkbox(
        "Blend trained Spatial-GNN" if gnn_available else "Blend Spatial-GNN (untrained)",
        value=gnn_available,
    )
    with st.expander("Difficulty / perception noise"):
        image_style = st.selectbox(
            "Texture", ["gradient_blobs", "gradient", "periodic", "noise"],
            help="'periodic' makes color continuity deliberately ambiguous",
        )
        color_sigma = st.slider("Edge color noise (sigma)", 0.0, 0.3, 0.0, 0.01)
        edge_flip_prob = st.slider("Edge type flip probability", 0.0, 0.3, 0.0, 0.01)
    if st.button("Generate puzzle", type="primary") or "pipeline" not in st.session_state:
        st.session_state.pipeline = make_pipeline(
            rows, cols, int(seed), topology, use_gnn,
            image_style=image_style,
            color_sigma=color_sigma,
            edge_flip_prob=edge_flip_prob,
        )
        st.session_state.reasoning = st.session_state.pipeline.reason()
        st.session_state.log = []

pipe: SparcPipeline = st.session_state.pipeline
reasoning = st.session_state.reasoning


def rerun_reasoning() -> None:
    st.session_state.reasoning = pipe.reason()


# ---------------------------------------------------------------------------
st.header("Assembly Hypothesis Engine")

col_scene, col_graph = st.columns(2)
with col_scene:
    st.subheader("Puzzle scene")
    tab_img, tab_contours = st.tabs(["Camera view", "Contours / placement"])
    with tab_img:
        st.image(render_scene_image(pipe.scene), caption="Rendered scattered scene")
    with tab_contours:
        st.pyplot(draw_scene(pipe.scene, pipe.environment.placed))

with col_graph:
    st.subheader("Spatial graph")
    if pipe.last_graph is not None:
        top = reasoning.top_hypotheses[0] if reasoning.top_hypotheses else None
        st.pyplot(draw_graph(pipe.last_graph, highlight=top))

# ---------------------------------------------------------------------------
st.subheader("Recommended next action")
if reasoning.next_action is None:
    st.success("No action needed — puzzle solved or no admissible hypotheses.")
else:
    act = reasoning.next_action
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Place piece", act.piece_id)
    c2.metric("Onto piece", act.target_piece_id)
    c3.metric("Confidence", f"{act.confidence:.2f}")
    c4.metric("Uncertainty", f"{act.uncertainty:.2f}")
    st.info(reasoning.explanation)

    bc1, bc2, bc3, bc4 = st.columns(4)
    top_hyp = reasoning.top_hypotheses[0]

    if bc1.button("▶ Simulate step"):
        result = pipe.act(reasoning)
        st.session_state.log.append(result)
        rerun_reasoning()
        st.rerun()
    if bc2.button("✔ Correct (human)"):
        pipe.apply_feedback(top_hyp, FeedbackOutcome.SUCCESS, source="human")
        pipe.environment.apply_success(top_hyp.piece_a)
        rerun_reasoning()
        st.rerun()
    if bc3.button("✘ Incorrect (human)"):
        pipe.apply_feedback(
            top_hyp, FeedbackOutcome.FAILED, failure_reason="human_rejected",
            source="human",
        )
        rerun_reasoning()
        st.rerun()
    if bc4.button("? Uncertain (human)"):
        pipe.apply_feedback(top_hyp, FeedbackOutcome.UNCERTAIN, source="human")
        rerun_reasoning()
        st.rerun()

if st.button("⏩ Run to completion"):
    pipe.run()
    rerun_reasoning()
    st.rerun()

# ---------------------------------------------------------------------------
st.subheader("Top ranked hypotheses")
if reasoning.top_hypotheses:
    left, right = st.columns([3, 2])
    with left:
        rows_df = [
            {
                "rank": i + 1,
                "piece": h.piece_a,
                "side": h.side_a,
                "target": h.piece_b,
                "target side": h.side_b,
                "rotation": h.relative_pose.rotation,
                "score": round(h.final_score, 3),
                "confidence": round(h.compatibility_score, 3),
                "uncertainty": round(h.uncertainty, 3),
                "reasoning": "; ".join(h.reasoning),
            }
            for i, h in enumerate(reasoning.top_hypotheses)
        ]
        st.dataframe(pd.DataFrame(rows_df), width="stretch", height=300)
    with right:
        st.pyplot(draw_hypothesis_scores(reasoning.top_hypotheses[:8]))

# ---------------------------------------------------------------------------
st.subheader("Memory & history")
mem_tab, fb_tab, cal_tab = st.tabs(
    ["Hypothesis memory", "Feedback log", "Calibration"]
)
with mem_tab:
    records = pipe.hypothesis_memory.all_records()
    if records:
        st.dataframe(
            pd.DataFrame([r.model_dump() for r in records]),
            width="stretch", height=260,
        )
    else:
        st.caption("No attempts recorded yet.")
with fb_tab:
    events = pipe.feedback_store.all_events()
    if events:
        st.dataframe(
            pd.DataFrame([e.model_dump() for e in events]),
            width="stretch", height=260,
        )
        st.bar_chart(pipe.feedback_store.outcome_counts())
    else:
        st.caption("No feedback yet.")
with cal_tab:
    st.json(pipe.feedback_store.calibration_stats())
    st.caption(
        "Confidence calibration: the gap between mean confidence on successes "
        "vs failures drives the calibrator's rescaling."
    )
