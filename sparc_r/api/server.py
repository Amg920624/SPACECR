"""Optional FastAPI server exposing the reasoning loop over HTTP.

Run with:
    uvicorn sparc_r.api.server:app --reload

Endpoints mirror the pipeline's two entry points plus memory inspection.
The server holds a single in-process session — adequate for the MVP and for
driving the system from external tools (e.g. a robot cell controller in
later stages).
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from sparc_r.api.schemas import FeedbackOutcome, ReasoningOutput
from sparc_r.config import load_config
from sparc_r.pipeline import SparcPipeline

app = FastAPI(title="SPARC-R", version="0.1.0")
_pipeline: Optional[SparcPipeline] = None


class NewSessionRequest(BaseModel):
    rows: int = 4
    cols: int = 4
    seed: int = 42
    topology: str = "knn"
    use_gnn: bool = False


class FeedbackRequest(BaseModel):
    hypothesis_id: str
    outcome: FeedbackOutcome
    failure_reason: Optional[str] = None


def _require_pipeline() -> SparcPipeline:
    if _pipeline is None:
        raise HTTPException(409, "No active session. POST /session first.")
    return _pipeline


@app.post("/session")
def new_session(req: NewSessionRequest) -> dict:
    global _pipeline
    cfg = load_config(
        overrides={
            "puzzle": {"rows": req.rows, "cols": req.cols, "seed": req.seed},
            "graph": {"topology": req.topology},
            "gnn": {"enabled": req.use_gnn},
        }
    )
    _pipeline = SparcPipeline(cfg)
    return {
        "pieces": len(_pipeline.scene.pieces),
        "anchor": sorted(_pipeline.environment.placed),
    }


@app.get("/reason", response_model=ReasoningOutput)
def reason() -> ReasoningOutput:
    pipe = _require_pipeline()
    output = pipe.reason()
    pipe._last_reasoning = output  # cache for /feedback by hypothesis_id
    return output


@app.post("/step")
def step() -> dict:
    pipe = _require_pipeline()
    result = pipe.step()
    return {
        "outcome": result.outcome.value if result.outcome else None,
        "failure_reason": result.failure_reason,
        "solved": result.solved,
        "placed": sorted(pipe.environment.placed),
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict:
    pipe = _require_pipeline()
    last: Optional[ReasoningOutput] = getattr(pipe, "_last_reasoning", None)
    if last is None:
        raise HTTPException(409, "Call /reason before posting feedback.")
    hyp = next(
        (h for h in last.top_hypotheses if h.hypothesis_id == req.hypothesis_id),
        None,
    )
    if hyp is None:
        raise HTTPException(404, f"Unknown hypothesis {req.hypothesis_id}")
    record = pipe.apply_feedback(
        hyp, req.outcome, failure_reason=req.failure_reason, source="human"
    )
    return record.model_dump()


@app.get("/memory")
def memory() -> dict:
    pipe = _require_pipeline()
    return {
        "records": [r.model_dump() for r in pipe.hypothesis_memory.all_records()],
        "feedback_events": [e.model_dump() for e in pipe.feedback_store.all_events()],
        "calibration": pipe.feedback_store.calibration_stats(),
        "subassemblies": [sorted(s) for s in pipe.spatial_memory.subassemblies()],
    }
