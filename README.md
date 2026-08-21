# Research & Evidence-Verification Agent

A multi-agent research system that takes a query, researches it via the web and a pgvector knowledge base, verifies every extracted claim against sourced evidence, drafts a report, and requires human approval before finalizing. Orchestrated with LangGraph, with a subset of tools also exposed via a custom MCP server, a FastAPI backend, and a Next.js frontend.

## What it does

1. **Plan** — decomposes a query into sub-tasks (web, knowledge-base, or both).
2. **Research** — runs web search + page fetch/extract and knowledge-base retrieval (via an MCP `search_documents` tool) concurrently.
3. **Verify** — extracts claims from findings, then verifies each claim against its best-matching source passage (SUPPORTED / CONTRADICTED / INSUFFICIENT + confidence). Low-confidence claims trigger an automatic retry loop that gathers more evidence.
4. **Report** — drafts a structured, evidence-only report with inline citations, flags contested/unsupported claims.
5. **Human review** — pauses via LangGraph's `interrupt()` for a human to approve, request revisions, or reject. Nothing becomes a `final_report` without approval.
6. **Export** — final reports can be downloaded as a server-rendered PDF (with charts) from the web UI.

See `Architecture.md` for the full system design, data flow, and phase-by-phase history.

## Stack

| Layer | Tech |
|---|---|
| Agent orchestration | LangGraph (StateGraph, Postgres checkpointer, `interrupt()` for HITL) |
| LLM/tool wrappers | LangChain |
| LLM | gpt-4o primary, gemini-3.1-flash-lite fallback (`agent/model_router.py`) |
| Database | PostgreSQL + pgvector (single schema, `db/models.py`) |
| Tool server | Custom MCP server (`research_mcp_server/`) — knowledge-base + persistence tools |
| API | FastAPI, SSE streaming, JSON-lines structured logging |
| Frontend | Next.js + Tailwind (`research-agent-ui/`) |
| PDF export | Server-side, WeasyPrint + matplotlib |

## Project layout

```
db/                     # SQLAlchemy models, session mgmt, bootstrap (single source of schema truth)
rag/                    # Chunk → embed → upsert → retrieve pipeline, backed by pgvector
agent/                  # LangGraph graph, nodes, model routing, HITL, MCP client
  nodes/                # planner, web_researcher, knowledge_retriever, evidence_verifier,
                         # report_generator, human_review
  tools/                # web_search, fetch_page, extract_content
research_mcp_server/    # Standalone MCP server (6 tools: search/retrieve/save/report/metadata)
api/                    # FastAPI app: routes, schemas, job persistence, PDF export
research-agent-ui/      # Next.js frontend (home, job list, job detail w/ live SSE)
evals/                  # Golden-dataset evals for claim extraction + evidence verification
documents/              # Source documents for RAG ingestion
tests/                  # pytest suite (routing, MCP wiring, auth — still growing)
```

## Getting started

```bash
# 1. Start Postgres + pgvector
docker compose up -d db

# 2. Create application tables
python -m app.db.bootstrap

# 3. Create LangGraph's checkpoint tables (once, before using interrupt()/run_review.py)
python -m app.agent.checkpointer_bootstrap

# 4. Index your documents/ folder into the RAG store
python -m app.rag.ingest
```

Configure secrets via `.env` (loaded by `config.py`, `pydantic-settings`) — never hardcode keys or read `os.environ` directly outside `config.py`.

### Run the agent

```bash
# Quick end-to-end smoke test (in-memory checkpointer, stops at review interrupt)
python -m app.agent.smoke_test "your query here"

# Full human-in-the-loop flow (real Postgres checkpointer)
python -m app.agent.run_review start "your query here"
python -m app.agent.run_review resume <thread_id> approved   # or: revise / rejected
```

### Run the MCP server standalone

```bash
python -m app.research_mcp_server.server --transport stdio
# or streamable-http (requires MCP_SERVER_API_KEY set in .env for auth)
python -m app.research_mcp_server.smoke_test   # direct function-level testing
```

### Run the API + frontend

```bash
# API (see api/main.py)
uvicorn api.main:app --reload

# Frontend
cd research-agent-ui
npm install
npm run dev   # expects NEXT_PUBLIC_API_BASE_URL, default http://localhost:8000
```

### Tests & evals

```bash
pytest tests/

# Run before merging any change to evidence_verifier.py or its prompts:
python -m evals.claim_extraction_eval
python -m evals.verification_accuracy_eval
```

## Status

Phases 0–7 and 9 are built (see `Architecture.md` for the full phase history and open items). Phase 8 (expanding the eval golden dataset beyond its current 4-case seed set) has not been done — current eval scores are not yet trustworthy.

Two items are flagged as unverified rather than guessed around — see `Architecture.md`'s "Open items" section before relying on them in production:
- Whether the Postgres checkpointer's async methods (`aput`/`aget_tuple`) actually work via LangGraph's default sync-wrapped-in-executor behavior, or need swapping to `AsyncPostgresSaver`.
- The exact return shape of `create_report` through `langchain-mcp-adapters` (handled defensively, not confirmed against the installed adapter version).

## Key invariants

- Every claim in a report traces to an `Evidence` object (claim, source, quote, confidence, supports_claim).
- No report becomes `final_report` without passing through human review and an `approved` decision.
- All model calls go through `ModelRouter` — no node calls an LLM client directly.
- All DB/web I/O from `agent/nodes/` goes through `agent/tools/`, `rag/retriever.py`, or the MCP server's tools — never ad hoc.
- Every node function returns a **partial** state update, never the full state.