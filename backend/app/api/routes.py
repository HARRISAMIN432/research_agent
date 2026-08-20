"""
POST /research/stream           -- start a job, run it as a background task,
                                    stream from event 0
POST /research/{job_id}/review  -- resume with a decision, same pattern
GET  /research/{job_id}/stream  -- (re)connect to a job's in-flight or
                                    just-finished event stream, optionally
                                    with `Last-Event-ID` to resume after a
                                    disconnect instead of replaying from 0

The graph run is decoupled from the HTTP response — see api/event_stream.py
for why and what that does/doesn't cover (single-process only, TTL'd replay
buffer, etc.). All three endpoints stream Server-Sent Events, each event
prefixed with an `id: N` line. Event shape (all events are
`data: <json>\\n\\n`):

    {"type": "node_update", "node": str, "model_used": str|None,
     "duration_ms": float}
    {"type": "awaiting_review", "job_id": str, "thread_id": str,
     "report_draft": str, "total_claims": int, "low_confidence_claims": [...]}
    {"type": "final_report", "job_id": str, "final_report": str}
    {"type": "rejected", "job_id": str, "human_decision": "rejected"}
    {"type": "status", "job_id": str, "status": str}  -- reconnect-only
    fallback when the original buffer has expired, see GET .../stream below
    {"type": "error", "detail": str}

See api/main.py's module docstring for the design decisions behind this
(thread_id == job_id, why claims/evidence aren't persisted in agent/nodes/).
"""
import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from fastapi.responses import Response
from app.agent.model_router import ModelRouter
from app.api.pdf_export import render_report_pdf

from app.agent.checkpointer import get_async_checkpointer
from app.agent.graph import build_graph
from app.agent.model_router import ModelRouter
from app.api import jobs
from app.api.event_stream import create_bus, get_bus, schedule_expiry
from app.api.logging_utils import StepTimer, log_node_event
from app.api.mcp_tools import call_create_report, tools_by_name
from app.api.schemas import JobStatusResponse, ReviewRequest, StartResearchAccepted, StartResearchRequest, JobListItem, JobListResponse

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


async def _run_graph(
    graph, inputs, *, job_id: str, thread_id: str, mcp_tools_index: dict, bus, is_resume: bool = False
):
    """Shared driver for both the start and resume flows. PUBLISHES SSE
    lines into `bus` (api/event_stream.JobEventBus) instead of yielding them
    directly to an HTTP response — see event_stream.py's module docstring
    for why. Runs as a background asyncio task; closes `bus` and schedules
    its expiry in a `finally` so that happens whether the run finished
    cleanly, paused at an interrupt, or raised.

    Handles persistence (job status, create_report) and publishes the
    terminal event itself, same responsibilities as the old _stream_graph
    had — only the delivery mechanism (publish vs. yield) changed.
    """
    config = {"configurable": {"thread_id": thread_id}}
    timer = StepTimer()
    interrupted_payload = None

    try:
        async for chunk in graph.astream(inputs, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                # Same detection already used by run_review.py/smoke_test.py's
                # .invoke() result — applied here to a streamed chunk instead.
                interrupted_payload = chunk["__interrupt__"][0].value
                break

            for node_name, partial in chunk.items():
                model_used = partial.get("model_used") if isinstance(partial, dict) else None
                # Real per-node duration, timed by the node itself via
                # graph.py's _with_timing() wrapper — not the old
                # time-since-last-chunk approximation, which reported the
                # max of both fan-out nodes as if it were either one's
                # individual duration. Falls back to the step timer only if
                # a node somehow didn't go through the wrapper (shouldn't
                # happen — defensive, not expected in normal operation).
                node_durations = partial.get("node_durations") if isinstance(partial, dict) else None
                duration_ms = (
                    node_durations.get(node_name) if node_durations and node_name in node_durations
                    else timer.elapsed_ms()
                )
                log_node_event(
                    logger,
                    node=node_name,
                    job_id=job_id,
                    thread_id=thread_id,
                    duration_ms=duration_ms,
                    model_used=model_used,
                )
                await bus.publish(
                    f"data: {json.dumps({'type': 'node_update', 'node': node_name, 'model_used': model_used, 'duration_ms': round(duration_ms, 1)})}\n\n"
                )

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

            # Persist claims/evidence on every interrupt, including "revise"
            # resumes that interrupt again — safe to call more than once now
            # that jobs.persist_claims_and_evidence dedups by claim text
            # (see its docstring for the exact tradeoff this makes).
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
            await bus.publish(f"data: {json.dumps(event)}\n\n")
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
            await bus.publish(
                f"data: {json.dumps({'type': 'final_report', 'job_id': job_id, 'final_report': final_state['final_report']})}\n\n"
            )
        elif final_state.get("human_decision") == "rejected":
            report_id = jobs.get_latest_report_id(job_id)
            if report_id:
                jobs.record_review_decision(job_id, report_id, "rejected", final_state.get("revision_notes"))
            jobs.update_job_status(job_id, "rejected")
            await bus.publish(
                f"data: {json.dumps({'type': 'rejected', 'job_id': job_id, 'human_decision': 'rejected'})}\n\n"
            )
        else:
            # No evidence at all / graph ended without reaching review —
            # same edge case smoke_test.py prints a bare report_draft for.
            jobs.update_job_status(job_id, "done")
            await bus.publish(
                f"data: {json.dumps({'type': 'final_report', 'job_id': job_id, 'final_report': final_state.get('report_draft')})}\n\n"
            )

    except Exception as exc:  # noqa: BLE001 - surface to the SSE stream instead of a bare 500 mid-stream
        logger.exception("graph run failed", extra={"job_id": job_id, "thread_id": thread_id})
        try:
            jobs.update_job_status(job_id, "error")
        except Exception:  # noqa: BLE001 - don't let a DB error mask the original one
            logger.exception("also failed to mark job as errored", extra={"job_id": job_id})
        await bus.publish(f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n")

    finally:
        await bus.close()
        schedule_expiry(job_id, bus)


@router.post("/research/stream")
async def start_research(payload: StartResearchRequest, request: Request):
    job = jobs.create_job(payload.query)
    job_id = str(job.id)
    thread_id = job_id  # see api/main.py docstring, decision 1

    mcp_tools = request.app.state.mcp_tools
    mcp_tools_index = tools_by_name(mcp_tools)
    bus = create_bus(job_id)

    async def _run():
        # Async saver — see agent/checkpointer.py's module docstring for why
        # this replaced the sync PostgresSaver here (Phase 7 completeness
        # fix).
        async with get_async_checkpointer() as checkpointer:
            graph = build_graph(router=ModelRouter(), checkpointer=checkpointer, tools=mcp_tools)
            inputs = {"query": payload.query, "verification_pass": 0, "job_id": job_id}
            await _run_graph(
                graph, inputs, job_id=job_id, thread_id=thread_id, mcp_tools_index=mcp_tools_index, bus=bus
            )

    # Background task: the graph run is NOT tied to this HTTP response's
    # lifetime anymore. If this connection drops, the run keeps going and
    # publishing into `bus`; a reconnect (or this same initial subscribe
    # below) just resumes reading from it. See event_stream.py.
    asyncio.create_task(_run())

    return StreamingResponse(bus.subscribe(after_id=0), media_type="text/event-stream")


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
    bus = create_bus(job_id)  # fresh bus for the resume half — see create_bus's docstring

    async def _run():
        async with get_async_checkpointer() as checkpointer:
            graph = build_graph(router=ModelRouter(), checkpointer=checkpointer, tools=mcp_tools)
            resume_command = Command(resume={"action": payload.action, "notes": payload.notes})
            await _run_graph(
                graph, resume_command, job_id=job_id, thread_id=thread_id,
                mcp_tools_index=mcp_tools_index, bus=bus, is_resume=True,
            )

    asyncio.create_task(_run())

    return StreamingResponse(bus.subscribe(after_id=0), media_type="text/event-stream")


@router.get("/research/{job_id}/stream")
async def reconnect_research_stream(job_id: str, request: Request):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="job_id must be a UUID")

    last_event_id = request.headers.get("last-event-id") or request.query_params.get("last_event_id")
    try:
        after_id = int(last_event_id) if last_event_id else 0
    except ValueError:
        after_id = 0

    bus = get_bus(job_id)
    if bus is not None:
        return StreamingResponse(bus.subscribe(after_id=after_id), media_type="text/event-stream")

    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")

    async def _status_only():
        yield f"data: {json.dumps({'type': 'status', 'job_id': job_id, 'status': job.status})}\n\n"

    return StreamingResponse(_status_only(), media_type="text/event-stream")

@router.get("/research", response_model=JobListResponse)
async def list_research_jobs(limit: int = 50):
    rows = jobs.list_jobs(limit=limit)
    return JobListResponse(
        jobs=[
            JobListItem(
                job_id=str(row.id),
                status=row.status,
                query=row.query,
                created_at=row.created_at.isoformat(),
                updated_at=row.updated_at.isoformat(),
            )
            for row in rows
        ]
    )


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
    
@router.get("/research/{job_id}/report.pdf")
async def get_report_pdf(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No research job with id={job_id}")
 
    report = jobs.get_latest_report(job_id)
    if report is None or not report.content:
        raise HTTPException(
            status_code=404,
            detail="No report has been generated for this job yet.",
        )
 
    evidence_rows = jobs.get_evidence_for_job(job_id)
 
    # Fresh router per request — same reasoning as everywhere else in this
    # file (see CLAUDE.md's Phase 7 "Design decisions" #4): last_model_used
    # is instance state, sharing one router across concurrent requests
    # would leak fallback events between them.
    router = ModelRouter()
 
    try:
        pdf_bytes = render_report_pdf(
            title="Research Report",
            query=job.query,
            job_id=job_id,
            status=job.status,
            report_markdown=report.content,
            evidence_rows=evidence_rows,
            router=router,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("PDF generation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {e}") from e
 
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="research-report-{job_id[:8]}.pdf"'
        },
    )