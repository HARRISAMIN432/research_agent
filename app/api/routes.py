"""
POST /research/stream   -- start a job, stream progress + pause for review
POST /research/{job_id}/review -- resume with a decision, stream the rest

Both endpoints stream Server-Sent Events. Event shape (all events are
`data: <json>\n\n`):

    {"type": "node_update", "node": str, "model_used": str|None,
     "duration_ms": float}
    {"type": "awaiting_review", "job_id": str, "thread_id": str,
     "report_draft": str, "total_claims": int, "low_confidence_claims": [...]}
    {"type": "final_report", "job_id": str, "final_report": str}
    {"type": "rejected", "job_id": str, "human_decision": "rejected"}
    {"type": "error", "detail": str}

See api/main.py's module docstring for the design decisions behind this
(thread_id == job_id, single-request start+stream, why claims/evidence
aren't persisted here).
"""
import json
import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command

from app.agent.checkpointer import get_async_checkpointer
from app.agent.graph import build_graph
from app.agent.model_router import ModelRouter
from app.api import jobs
from app.api.logging_utils import StepTimer, log_node_event
from app.api.mcp_tools import call_create_report, tools_by_name
from app.api.schemas import JobStatusResponse, ReviewRequest, StartResearchAccepted, StartResearchRequest

logger = logging.getLogger("api.routes")
router = APIRouter()


def _extract_report_id(mcp_result) -> str | None:
    """The create_report MCP tool returns a CreateReportOutput(report_id,
    version) server-side, but langchain-mcp-adapters may hand it back as a
    dict, a pydantic-like object, or a raw string depending on version and
    whether the tool's output schema round-trips through the adapter.
    FLAGGED, NOT VERIFIED against your installed langchain-mcp-adapters
    version — handling the shapes I can reasonably expect rather than
    assuming one."""
    if mcp_result is None:
        return None
    if isinstance(mcp_result, dict):
        return mcp_result.get("report_id")
    if hasattr(mcp_result, "report_id"):
        return str(mcp_result.report_id)
    if isinstance(mcp_result, str):
        try:
            parsed = json.loads(mcp_result)
            return parsed.get("report_id")
        except (json.JSONDecodeError, AttributeError):
            logger.warning("Could not parse report_id out of create_report result: %r", mcp_result)
            return None
    return None


async def _stream_graph(
    graph, inputs, *, job_id: str, thread_id: str, mcp_tools_index: dict, is_resume: bool = False
):
    """Shared driver for both the start and resume flows. Yields SSE lines.
    Handles persistence (job status, create_report) and emits the terminal
    event itself, so both route handlers can just `return
    StreamingResponse(_stream_graph(...))`.
    """
    config = {"configurable": {"thread_id": thread_id}}
    timer = StepTimer()
    interrupted_payload = None

    try:
        async for chunk in graph.astream(inputs, config=config, stream_mode="updates"):
            duration_ms = timer.elapsed_ms()

            if "__interrupt__" in chunk:
                # Same detection already used by run_review.py/smoke_test.py's
                # .invoke() result — applied here to a streamed chunk instead.
                interrupted_payload = chunk["__interrupt__"][0].value
                break

            for node_name, partial in chunk.items():
                model_used = partial.get("model_used") if isinstance(partial, dict) else None
                log_node_event(
                    logger,
                    node=node_name,
                    job_id=job_id,
                    thread_id=thread_id,
                    duration_ms=duration_ms,
                    model_used=model_used,
                )
                yield f"data: {json.dumps({'type': 'node_update', 'node': node_name, 'model_used': model_used, 'duration_ms': round(duration_ms, 1)})}\n\n"

        if interrupted_payload is not None:
            # Full state snapshot needed for claims/evidence, which aren't
            # in interrupted_payload (that's just report_draft + counts —
            # see human_review_node's summary payload).
            snapshot = await graph.aget_state(config)
            state_values = snapshot.values

            report_result = await call_create_report(
                mcp_tools_index,
                job_id=job_id,
                content=interrupted_payload["report_draft"],
                is_final=False,
            )
            report_id = _extract_report_id(report_result)
            if report_id is None:
                logger.warning(
                    "create_report succeeded but report_id couldn't be extracted; "
                    "the /review endpoint's ReviewDecision linkage will fall back to "
                    "a fresh DB lookup of the latest report for this job.",
                    extra={"job_id": job_id},
                )

            # Persist claims/evidence exactly once per job, on the FIRST
            # interrupt only (i.e. not on a "revise" resume that interrupts
            # again) — see jobs.persist_claims_and_evidence's docstring.
            if not is_resume:
                jobs.persist_claims_and_evidence(
                    job_id, state_values.get("claims", []), state_values.get("evidence", [])
                )

            jobs.update_job_status(job_id, "awaiting_review")

            event = {
                "type": "awaiting_review",
                "job_id": job_id,
                "thread_id": thread_id,
                "report_draft": interrupted_payload["report_draft"],
                "total_claims": interrupted_payload.get("total_claims"),
                "low_confidence_claims": interrupted_payload.get("low_confidence_claims"),
            }
            yield f"data: {json.dumps(event)}\n\n"
            return

        # Loop finished without an interrupt — either the graph completed
        # end-to-end (rejected/approved resolved within this same stream, on
        # a resume call) or it ended early with no evidence at all (same
        # edge case smoke_test.py handles). Read the authoritative final
        # state from the checkpointer rather than re-deriving it from
        # streamed partials.
        snapshot = await graph.aget_state(config)
        final_state = snapshot.values

        if final_state.get("final_report"):
            report_result = await call_create_report(
                mcp_tools_index, job_id=job_id, content=final_state["final_report"], is_final=True
            )
            report_id = _extract_report_id(report_result) or jobs.get_latest_report_id(job_id)
            if report_id:
                jobs.record_review_decision(job_id, report_id, "approved", None)
            jobs.update_job_status(job_id, "done")
            yield f"data: {json.dumps({'type': 'final_report', 'job_id': job_id, 'final_report': final_state['final_report']})}\n\n"
        elif final_state.get("human_decision") == "rejected":
            report_id = jobs.get_latest_report_id(job_id)
            if report_id:
                jobs.record_review_decision(job_id, report_id, "rejected", final_state.get("revision_notes"))
            jobs.update_job_status(job_id, "rejected")
            yield f"data: {json.dumps({'type': 'rejected', 'job_id': job_id, 'human_decision': 'rejected'})}\n\n"
        else:
            # No evidence at all / graph ended without reaching review —
            # same edge case smoke_test.py prints a bare report_draft for.
            jobs.update_job_status(job_id, "done")
            yield f"data: {json.dumps({'type': 'final_report', 'job_id': job_id, 'final_report': final_state.get('report_draft')})}\n\n"

    except Exception as exc:  # noqa: BLE001 - surface to the SSE stream instead of a bare 500 mid-stream
        logger.exception("graph run failed", extra={"job_id": job_id, "thread_id": thread_id})
        try:
            jobs.update_job_status(job_id, "error")
        except Exception:  # noqa: BLE001 - don't let a DB error mask the original one
            logger.exception("also failed to mark job as errored", extra={"job_id": job_id})
        yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"


@router.post("/research/stream")
async def start_research(payload: StartResearchRequest, request: Request):
    job = jobs.create_job(payload.query)
    job_id = str(job.id)
    thread_id = job_id  # see api/main.py docstring, decision 1

    mcp_tools = request.app.state.mcp_tools
    mcp_tools_index = tools_by_name(mcp_tools)

    async def _gen():
        # Async saver — see agent/checkpointer.py's module docstring for why
        # this replaced the sync PostgresSaver here (Phase 7 completeness
        # fix). A sync `with` previously worked syntactically inside an
        # async generator, but wasn't actually correct for an async graph.
        async with get_async_checkpointer() as checkpointer:
            graph = build_graph(router=ModelRouter(), checkpointer=checkpointer, tools=mcp_tools)
            inputs = {"query": payload.query, "verification_pass": 0, "job_id": job_id}
            async for line in _stream_graph(
                graph, inputs, job_id=job_id, thread_id=thread_id, mcp_tools_index=mcp_tools_index
            ):
                yield line

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.post("/research/{job_id}/review")
async def review_research(job_id: str, payload: ReviewRequest, request: Request):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="job_id must be a UUID")

    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    if job.status != "awaiting_review":
        raise HTTPException(status_code=409, detail=f"job is '{job.status}', not awaiting review")

    thread_id = job_id
    mcp_tools = request.app.state.mcp_tools
    mcp_tools_index = tools_by_name(mcp_tools)

    async def _gen():
        async with get_async_checkpointer() as checkpointer:
            graph = build_graph(router=ModelRouter(), checkpointer=checkpointer, tools=mcp_tools)
            resume_command = Command(resume={"action": payload.action, "notes": payload.notes})
            async for line in _stream_graph(
                graph, resume_command, job_id=job_id, thread_id=thread_id, mcp_tools_index=mcp_tools_index, is_resume=True
            ):
                yield line

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.get("/research/{job_id}", response_model=JobStatusResponse)
async def get_research_job(job_id: str):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="job_id must be a UUID")

    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")

    return JobStatusResponse(
        job_id=str(job.id),
        status=job.status,
        query=job.query,
        created_at=job.created_at.isoformat(),
        updated_at=job.updated_at.isoformat(),
    )