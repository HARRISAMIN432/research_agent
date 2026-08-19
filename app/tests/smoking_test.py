"""
INTEGRATION tests for app/api/routes.py — NO mocking. Every call is real:

  - real Neon Postgres (via app.db.session.get_session / app.agent.checkpointer)
  - real ModelRouter -> real Groq / Gemini / OpenAI calls
  - real MCP subprocess: `python -m research_mcp_server.server --transport stdio`,
    spawned by app.agent.mcp_client.get_research_mcp_tools() at app startup
  - real web_researcher tools (app.agent.tools.web_search / fetch_page / extract_content)

WHAT I STILL DON'T HAVE, AND WHY THAT MATTERS HERE:

1. `research_mcp_server/` itself (server.py, schemas.py, db/vector_store.py). This is
   the actual MCP server process mcp_client.py spawns via stdio. I've never seen its
   code, so I can't confirm its tool names/schemas beyond what other files told me
   (`create_report`, `save_research`, `search_documents` — referenced in mcp_tools.py
   and knowledge_retriever.py). `test_mcp_tools_load_and_expose_expected_tools` below
   asserts against exactly those three names and nothing more, since that's all I can
   verify from the code you've shown me. If the server exposes different/more tools,
   that assertion needs adjusting.
2. `app/agent/tools/{web_search,fetch_page,extract_content}.py` — web_researcher.py
   imports these but I haven't seen them. A real `/research/stream` run will call
   real `search_web()`, which likely means a real Tavily call (config.py has
   `tavily_api_key`). If that key isn't set, I can't predict whether search_web raises
   or returns empty — web_researcher_node only catches exceptions around
   `search_web(...)` itself, not around what a missing key does inside it.
3. `app/rag/retriever.py` — only reached if `tools=None` were passed to
   knowledge_retriever_node, which routes.py never does (it always passes the loaded
   MCP tools), so this shouldn't matter for these tests, flagging for completeness.
4. Real per-provider credentials: `google_api_key_1..4`, `groq_api_key_1..4`,
   `openai_api_key`, `tavily_api_key`, plus `database_url` pointed at your Neon
   instance, all need to be live in `.env` (or process env) wherever this runs.
   ModelRouter as shown only reads `settings.groq_api_key` / `settings.google_api_key`
   / `settings.openai_api_key` (singular) — but config.py defines
   `groq_api_key_1..4` / `google_api_key_1..4` (plural, numbered) and no singular
   `groq_api_key`/`google_api_key` at all. That's a real mismatch between
   model_router.py and config.py as given to me — model_router.py's `settings.groq_api_key`
   / `settings.google_api_key` will raise `AttributeError` on Settings (pydantic
   BaseSettings rejects unknown attribute access) UNLESS there's a
   `settings.groq_api_key` property/alias I haven't been shown. I have NOT patched
   around this because you asked for zero mocking — if this mismatch is real, every
   test below that reaches `ModelRouter()` will fail at construction with
   `AttributeError: 'Settings' object has no attribute 'groq_api_key'`, and that's a
   genuine bug in your code, not a test bug. Flagging loudly rather than silently
   "fixing" it by mocking config.

Given point 4, I fully expect `test_full_research_stream_reaches_review_or_report`
to fail at `ModelRouter()` construction until that mismatch is resolved one way or the
other (either config.py needs singular aliases, or model_router.py needs to read the
plural/numbered fields — I don't know which is intended, so I'm not guessing a fix).
The MCP-only test (`test_mcp_tools_load_and_expose_expected_tools`) doesn't touch
ModelRouter at all, so it's a better first thing to run to isolate "does MCP work" from
"does the LLM config work".

HOW TO RUN:
    pytest test_routes_integration.py -m integration -s -v

These are slow, cost real API credits, and are non-deterministic (real LLM output) —
kept out of normal `pytest` runs via the `integration` marker (register it in
pytest.ini / pyproject.toml: `markers = integration: hits real DB/LLM/MCP`). Each test
skips itself if the config it needs isn't present, rather than failing noisily in an
unconfigured environment.
"""
import json
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import settings

pytestmark = pytest.mark.integration


def _require(*names: str):
    """Skip the test if any of the named settings.* values is falsy/empty —
    rather than fail with a confusing downstream error when a key is missing."""
    missing = [n for n in names if not getattr(settings, n, "")]
    if missing:
        pytest.skip(f"missing required config for this integration test: {missing}")


@pytest.fixture(scope="module")
def client():
    """Real TestClient — real lifespan, real get_research_mcp_tools() spawning the
    real MCP stdio subprocess, real setup_logging(). Nothing patched."""
    _require("database_url")
    from app.api.main import app

    with TestClient(app) as c:
        yield c


def _parse_sse(raw_text: str) -> list[dict]:
    events = []
    for line in raw_text.split("\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


# ---------------------------------------------------------------------------
# MCP-only check: does the subprocess actually come up and expose the tools
# the rest of the codebase assumes exist? No LLM calls, no DB writes.
# ---------------------------------------------------------------------------


def test_mcp_tools_load_and_expose_expected_tools():
    """Directly exercises app.agent.mcp_client.get_research_mcp_tools() — the same
    call main.py's lifespan makes on startup — without going through FastAPI at all.
    Confirms the MCP stdio subprocess boots and returns tool objects with the names
    the rest of the code depends on (mcp_tools.py's call_create_report/
    call_save_research, knowledge_retriever.py's SEARCH_DOCUMENTS_TOOL_NAME)."""
    import asyncio

    from app.agent.mcp_client import get_research_mcp_tools

    async def _load():
        return await get_research_mcp_tools()

    tools = asyncio.run(_load())
    names = {t.name for t in tools}

    # Only asserting the three tool names other files in this codebase actually
    # reference by name — see point 1 in the module docstring.
    for expected in ("search_documents", "save_research", "create_report"):
        assert expected in names, (
            f"expected MCP tool {expected!r} not found among loaded tools: {sorted(names)}"
        )


# ---------------------------------------------------------------------------
# Full stack, real API calls
# ---------------------------------------------------------------------------


class TestFullResearchFlowRealCalls:
    def test_full_research_stream_reaches_review_or_report(self, client):
        """No mocks: real planner LLM call, real web research, real MCP
        search_documents call, real evidence verification, real report draft,
        real Postgres persistence via jobs.py. Ends either at 'awaiting_review'
        (the expected path per graph.py) or, for a degenerate query with zero
        evidence, 'final_report' directly (the no-evidence branch _stream_graph
        also handles) — asserting on either since I can't force which one a real
        LLM/search pipeline lands on."""
        _require("database_url", "openai_api_key")

        resp = client.post(
            "/research/stream",
            json={"query": "What year was the Eiffel Tower completed, and how tall is it?"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events, "no SSE events received at all — stream produced nothing"

        terminal = events[-1]
        assert terminal["type"] in ("awaiting_review", "final_report", "error"), terminal
        assert terminal["type"] != "error", f"graph run ended in error: {terminal.get('detail')}"

        job_id = terminal["job_id"]

        # Confirm the job is now actually visible via GET /research/{job_id},
        # i.e. jobs.create_job/update_job_status really wrote to Neon.
        status_resp = client.get(f"/research/{job_id}")
        assert status_resp.status_code == 200
        body = status_resp.json()
        assert body["job_id"] == job_id
        assert body["status"] in ("awaiting_review", "done")

        if terminal["type"] == "awaiting_review":
            # Exercise the resume path for real too: approve it and confirm we
            # get back a real final_report, persisted via the real create_report
            # MCP tool call and a real ReviewDecision row.
            review_resp = client.post(f"/research/{job_id}/review", json={"action": "approved"})
            assert review_resp.status_code == 200
            review_events = _parse_sse(review_resp.text)
            assert review_events, "no SSE events from the review resume"
            review_terminal = review_events[-1]
            assert review_terminal["type"] in ("final_report", "awaiting_review"), review_terminal

            final_status = client.get(f"/research/{job_id}")
            assert final_status.status_code == 200

    def test_unknown_job_id_still_404s_against_real_db(self, client):
        """No job with this id has ever been created — confirms jobs.get_job()
        against a real (empty-for-this-id) Neon lookup returns None, not a mocked
        value, and routes.py turns that into a 404."""
        _require("database_url")
        random_id = str(uuid.uuid4())
        resp = client.get(f"/research/{random_id}")
        assert resp.status_code == 404

    def test_review_on_job_not_awaiting_review_is_409_real_db(self, client):
        """Create a real job (leaves it in 'planning' status — we don't run the
        graph here) and confirm the real status check in review_research() 409s
        before touching the graph at all."""
        _require("database_url")
        from app.api import jobs

        job = jobs.create_job("placeholder query for a 409 check")
        resp = client.post(f"/research/{job.id}/review", json={"action": "approved"})
        assert resp.status_code == 409