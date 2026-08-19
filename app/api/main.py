"""
Phase 7 API layer. Wraps agent/graph.py's compiled graph behind FastAPI,
streaming node-by-node progress over SSE instead of run_review.py's
print-and-block CLI flow.

Design decisions made here (flagging since these weren't specified anywhere
in the repo I was given):

1. thread_id == job_id (as a string). LangGraph needs a thread_id for the
   checkpointer; db.models.ResearchJob needs its own primary key. Rather
   than track two separate ids and a mapping table between them, this reuses
   the ResearchJob's UUID as the LangGraph thread_id directly — one id per
   run, everywhere. If you later want jobs resumable under a different
   thread_id (e.g. forking a review), split these back apart.

2. One graph run per HTTP request/response cycle: POST /research/stream
   both starts the job AND streams it (SSE) in a single call, rather than
   POST /research (fire-and-forget) + separate GET .../stream (poll an
   in-progress run). This avoids needing an in-process job registry /
   pub-sub layer to let a second connection attach to an already-running
   graph — out of scope for a resume-worthy demo project. The tradeoff:
   if the client disconnects mid-stream, the graph keeps running server-side
   (LangGraph doesn't know the HTTP connection dropped) until it hits the
   interrupt or finishes; call POST /research/{job_id}/review afterward
   using the job_id from your last received event to resume normally.

3. Claims/Evidence are NOT persisted to db.models.Claim/Evidence here — see
   api/jobs.py's module docstring for why (I don't have agent/schemas.py).

4. ModelRouter is instantiated fresh per request (not shared on app.state).
   ModelRouter.last_model_used is instance state read by nodes into
   state["model_used"] — sharing one router across concurrent requests would
   let one request's fallback event leak into another's logs. Rebuilding the
   underlying ChatOpenAI/ChatGoogleGenerativeAI clients per-request is not
   free, but it's the correct-by-construction choice without changing
   ModelRouter itself. If this becomes a real cost, the fix is making
   ModelRouter.invoke() thread the model-used signal through its return
   value/a contextvar instead of `self.last_model_used`.

5. Checkpointer: uses agent/checkpointer.py's get_async_checkpointer()
   (AsyncPostgresSaver), not the sync get_checkpointer(). This was
   originally flagged as unverified — the sync PostgresSaver was being used
   from an async call path on the assumption that LangGraph's base
   checkpoint saver class falls back to running sync methods in a thread
   executor. That assumption turned out to be wrong to rely on:
   LangGraph's own docs are explicit that PostgresSaver and
   AsyncPostgresSaver are separate implementations for separate use cases,
   not one falling back to the other. Fixed by adding a real async saver in
   checkpointer.py — see that file's module docstring.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.logging_utils import setup_logging
from app.api.routes import router
from app.agent.mcp_client import get_research_mcp_tools


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    # Load MCP tools ONCE per process, per mcp_client.py's own docstring
    # ("call this once at graph-build time, not per-node-invocation") —
    # here that's once at API startup, reused across all requests.
    app.state.mcp_tools = await get_research_mcp_tools()
    yield
    # No explicit MCP client teardown here: get_research_mcp_tools() doesn't
    # return the underlying MultiServerMCPClient, only its tools, so there's
    # nothing to close from this side. Flagging in case that client holds a
    # long-lived stdio subprocess that should be terminated on shutdown —
    # I don't have visibility into MultiServerMCPClient's lifecycle contract.


app = FastAPI(
    title="Research & Evidence-Verification Agent API",
    description="Phase 7: FastAPI wrapper over the LangGraph research agent, with SSE streaming and structured logging.",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}