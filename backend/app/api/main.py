from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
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
app.add_middleware(
    CORSMiddleware,
    # Next.js dev server. Add your deployed frontend origin(s) too once you
    # have one — SSE (EventSource-style fetch streaming) still goes through
    # normal CORS preflight rules for POST, hence the OPTIONS 405 without
    # this middleware.
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Last-Event-ID"],
)

app.include_router(router)


@app.get("/health")
async def healthz():
    return {"status": "ok"}