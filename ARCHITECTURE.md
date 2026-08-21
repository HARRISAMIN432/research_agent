# Architecture

## Overview

The system is a LangGraph state machine (`agent/graph.py`) wrapped by a FastAPI service (`api/`), backed by a single PostgreSQL + pgvector database (`db/`), with a subset of I/O exposed as a standalone MCP server (`research_mcp_server/`) and a Next.js frontend (`research-agent-ui/`) on top.

```
                    ┌─────────────────────┐
                    │   Next.js frontend   │
                    │  (research-agent-ui) │
                    └──────────┬───────────┘
                               │ HTTP / SSE
                    ┌──────────▼───────────┐
                    │      FastAPI API      │
                    │        (api/)         │
                    └──────────┬───────────┘
                               │ .ainvoke() / .astream()
                    ┌──────────▼───────────┐
                    │   LangGraph agent     │
                    │      (agent/)         │
                    └──┬────────────────┬──┘
                       │                │
              ┌────────▼──────┐   ┌─────▼─────────────┐
              │ agent/tools/   │   │  MCP client        │
              │ (web search,   │   │  → research_mcp_    │
              │  fetch, extract)│   │    server tools     │
              └────────────────┘   └─────────┬──────────┘
                                              │
                                   ┌──────────▼──────────┐
                                   │  research_mcp_server  │
                                   │  (search/retrieve/    │
                                   │   save/report/meta)   │
                                   └──────────┬──────────┘
                                              │
                       ┌──────────────────────▼──────────────────────┐
                       │       PostgreSQL + pgvector (single DB)       │
                       │  db/models.py schema  +  LangGraph checkpoint │
                       │  tables (separate, owned by langgraph-        │
                       │  checkpoint-postgres)                         │
                       └────────────────────────────────────────────┘
```

## The graph (`agent/graph.py`)

`build_graph(router=None, checkpointer=None, tools=None)` assembles a `StateGraph` over `ResearchState`.

**Nodes:**

| Node | Type | Purpose |
|---|---|---|
| `planner` | sync, LLM | Decomposes the query into `SubTask`s (web / kb / both). Falls back to one combined sub-task if the LLM call fails. |
| `web_researcher` | sync | For each web/both sub-task: `search_web` → `fetch_page` → `extract_content`, top 3 results per sub-task. Fetch+extract now run concurrently (`ThreadPoolExecutor`, `MAX_FETCH_WORKERS=8`). |
| `knowledge_retriever` | **async** | Calls the MCP `search_documents` tool when `tools` is passed into `build_graph()`; falls back to `rag/retriever.py` directly if not. Per-subtask searches run concurrently via `asyncio.gather()`. |
| `evidence_verifier` | sync/threaded, LLM | Extracts claims, then verifies each against its best-matching passage. Verification is now **batched per subtask** (one structured-output call per subtask instead of per claim) and subtasks run concurrently (`ThreadPoolExecutor`, `MAX_WORKERS=6`). Falls back to one-call-per-claim (`_verify_claim_single`) if a batch call fails or its claim_id set doesn't match the input. Claims below 0.6 confidence populate `low_confidence_claim_ids`. |
| `gather_more_evidence` | **async** | Retry-loop composition (not in `nodes/` — defined directly in `graph.py` since it's graph-wiring, not a new capability). Calls `web_researcher_node` and `knowledge_retriever_node` sequentially in-process, merges their partial updates, loops back into `evidence_verifier`. Only used on retries — the first-pass fan-out is untouched. |
| `report_generator` | sync, LLM | Drafts from `evidence` only (never raw findings). Inline citations, flags low-confidence claims, incorporates `revision_notes` on a "revise" decision. Structured markdown output (title → executive summary → themed sections → key takeaways → contested/unsupported claims), targeting ~120–180 words of analysis per supported claim. |
| `human_review` | sync | Builds a summary payload and calls `interrupt()`. Resumes with `{action: approved\|revise\|rejected, notes}`. Sets `final_report` only on `approved`. |

**Routing:**
- `route_after_verification` — sends low-confidence claims to `gather_more_evidence` instead of re-entering the original fan-out (avoids a fan-in risk on retry).
- `route_after_review` — branches on the human's decision.

**Async note:** Only `knowledge_retriever` and `gather_more_evidence` are async; the rest of the graph is sync. Any caller must use `.ainvoke()`/`.astream()`, not `.invoke()`, once the graph is compiled — see "Open items" below for the checkpointer implication.

## State (`agent/state.py`, `agent/schemas.py`)

`ResearchState` is a TypedDict. List fields (`research_results`, `retrieved_docs`, `claims`, `evidence`, `errors`) use `operator.add` reducers so LangGraph merges parallel-branch outputs instead of overwriting — any new list field a parallel branch could also write needs the same treatment.

In-flight Pydantic types (`schemas.py`: `SubTask`, `RawFinding`, `RetrievedDoc`, `Claim`, `Evidence`) live only in graph state during a run and mirror — but are distinct from — their persisted counterparts in `db/models.py`.

**Node contract:** every node returns a **partial** state update; never mutates state in place or returns the full state.

## Model routing (`agent/model_router.py`)

`ModelRouter` (and its structured-output counterpart `StructuredModelRouter`) tries gpt-4o first, catches any exception, and retries on gemini-3.1-flash-lite. Tracks `last_model_used` for observability. A `ModelRouter()` is instantiated fresh per API request rather than shared on `app.state`, since `last_model_used` is instance state and sharing would leak fallback events across concurrent requests.

Groq (used as one of the rotated fallback providers) is throttled **per API key** via a `threading.Lock`-guarded timestamp dict, not one global cooldown — the earlier global-timestamp version serialized every Groq call regardless of which of the 4 rotated keys was used, so the 4-key rotation was providing failover only, no concurrency.

## Database (`db/`)

Single Postgres+pgvector database, two independently-managed sets of tables:

1. **Application schema** (`db/models.py`, created via `python -m app.db.bootstrap`):
   - `Document`, `Chunk` (with a `Vector(embedding_dim)` column) — the RAG corpus
   - `ResearchJob` — one row per end-to-end query→report run
   - `ResearchFinding` — raw findings persisted via MCP's `save_research`
   - `Claim`, `Evidence` — persisted mirrors of the in-flight `agent/schemas.py` versions
   - `Report`, `ReviewDecision` — versioned report drafts + HITL decisions
2. **LangGraph checkpoint tables** (created via `python -m app.agent.checkpointer_bootstrap`) — owned by `langgraph-checkpoint-postgres`, not defined in `models.py`, never hand-edited.

`bootstrap.py` uses `Base.metadata.create_all` directly (no migrations yet). Introduce Alembic (`db/migrations/`, currently empty) before the schema needs its first real change against data worth keeping.

**Access rules:**
- Anything touching `Chunk`/embeddings goes through `rag/retriever.py` (or `research_mcp_server/db/vector_store.py`, which itself delegates to it) — never raw `Chunk` queries elsewhere.
- Anything touching `ResearchFinding`/`Report`/`ReviewDecision` outside `rag/` goes through `research_mcp_server/db/metadata_store.py`.
- `save_research`/`create_report` require an existing `ResearchJob` row.

## RAG pipeline (`rag/`)

Chunk → embed → upsert → retrieve.
- `ingest.py` — CLI to (re)index `documents/`
- `chunking.py` — document-type-aware chunking
- `embeddings.py` — embedding model wrapper
- `retriever.py` — similarity + metadata-filtered retrieval; single implementation, called both by the MCP server and (as a fallback) by `knowledge_retriever_node`

## MCP server (`research_mcp_server/`)

Standalone `FastMCP` server, runnable independently of the agent process (`python -m app.research_mcp_server.server --transport stdio|streamable-http`).

| Tool | Backed by |
|---|---|
| `search_documents` | `db/vector_store.py` → `rag/retriever.py` |
| `retrieve_document` | `db/vector_store.py` (re-joins chunks in order) |
| `search_notes` | `db/vector_store.py`, pinned to `category="notes"` |
| `save_research` | `db/metadata_store.py` → `ResearchFinding` |
| `create_report` | `db/metadata_store.py` → `Report`, auto-increments `version` per job |
| `get_source_metadata` | `db/metadata_store.py`, dispatches on UUID-shaped vs. URL `source` string (heuristic, not a real type discriminator) |

Every tool has Pydantic input/output schemas (`schemas.py`) — none return a raw dict. `tools/` files are thin converters to `db/` calls; no business logic there.

**Auth:** `streamable-http` requires `MCP_SERVER_API_KEY` (checked via the SDK's real `TokenVerifier`/`AuthSettings`) and refuses to start without it — a single shared secret, not OAuth. `stdio` is unaffected by design (this SDK's auth layer is HTTP-only).

**Agent integration is opt-in:** `knowledge_retriever_node` calls `search_documents` via this server only when `build_graph()` is given `tools=await get_research_mcp_tools()`; otherwise it falls back to calling `rag/retriever.py` directly. `save_research`/`create_report` are not yet called from the agent side — persistence happens at the API layer instead (see below).

## API layer (`api/`)

FastAPI app added in Phase 7, patched in Phase 9.

```
api/
├── main.py            # app, lifespan (loads MCP tools once), CORS
├── routes.py           # POST /research/stream, POST /research/{id}/review,
                         # GET /research/{id}, GET /research?limit=, GET /research/{id}/report.pdf
├── schemas.py          # HTTP request/response models
├── jobs.py             # ResearchJob / ReviewDecision DB access (API-layer only)
├── mcp_tools.py         # save_research/create_report MCP tool call helpers
├── event_stream.py      # JobEventBus — see SSE lifecycle note below
├── pdf_export.py         # server-side PDF rendering (WeasyPrint + matplotlib)
└── logging_utils.py     # JSON log formatter + per-node structured event logging
```

**Design decisions:**
1. `thread_id == job_id` (same UUID as a string) — one id, no separate mapping table.
2. One HTTP request per graph run: `POST /research/stream` starts and streams in the same call; `POST /research/{job_id}/review` does the same for the resume half. No separate poll/attach endpoint.
3. **Persistence lives in the API layer**, not `agent/nodes/`. `POST /research/stream` creates the `ResearchJob` row; both endpoints call `create_report` when a draft/final report is produced; `ReviewDecision` rows are written directly (job-layer DB access — there's no MCP tool for that table).
4. `ModelRouter()` instantiated fresh per request (see model routing above).

**SSE lifecycle (important for any client):** a `JobEventBus` closes the moment `awaiting_review` fires; `/review`'s resume opens a **brand new bus** under the same `job_id`. Any client must reconnect (`GET /research/{job_id}/stream`) after submitting a review — one persistent connection does not cover a job's full lifecycle across a review pause. (This caused a real bug in the frontend, fixed by a `reconnectKey` bump on review submission — see below.)

## Frontend (`research-agent-ui/`)

Next.js + Tailwind, against the Phase 7 API (`NEXT_PUBLIC_API_BASE_URL`).

```
src/
├── app/
│   ├── page.tsx                 # home: new-query form + 5 most recent cases
│   ├── jobs/page.tsx             # full case log (table)
│   └── jobs/[jobId]/page.tsx     # job detail (server: initial fetch only)
├── components/
│   ├── NewQueryForm.tsx          # POST /research/stream, then routes to /jobs
│   ├── JobDetailStream.tsx       # client: owns all live state, reconnects on review
│   └── StatusStamp.tsx           # status badge, still-live vs terminal
└── lib/
    ├── api.ts                    # fetch wrappers + readSseStream()
    ├── types.ts                  # mirrors api/schemas.py + SSE event shapes
```

Notable implementation details:
- `report_draft`/`final_report` sometimes arrive as a LangChain-style content object (`{type, text, extras}`) rather than a plain string — the frontend defensively coerces this (`coerceReportText()`); the real fix belongs upstream in `report_generator.py`.
- PDF export was originally client-side (`jsPDF`) and has since been replaced by the server-side `GET /research/{job_id}/report.pdf` endpoint; `lib/pdf.ts` and the `jspdf` dependency were removed.
- After starting a job, `job_id` isn't available until the graph finishes, so "Start research" routes to `/jobs` rather than deep-linking to the new job.
- Fonts fall back to system stacks — the intended Google Fonts need network access unavailable in the build environment.

## Evals (`evals/`)

Golden-dataset evaluations for the two most regression-prone parts of the system: claim extraction and evidence verification. Both scripts import real functions from `agent/nodes/evidence_verifier.py` rather than reimplementing them, so a prompt/schema change there is what these evals test.

- `golden_dataset/dataset.json` — **4-case starter set only**, hand-written, not derived from real corpus/runs. Enough to smoke-test that the eval scripts run, not enough to trust an accuracy number.
- `claim_extraction_eval.py` — precision/recall via token-Jaccard matching (no embedding-based matcher wired in yet).
- `verification_accuracy_eval.py` — 3-way SUPPORTED/CONTRADICTED/INSUFFICIENT accuracy + confusion matrix, run directly against the verify prompt/schema (not through `_verify_claim`, which collapses the verdict to a bool).

**Rule:** run both evals before merging any change to `evidence_verifier.py` or its prompts.

## Phase history

| Phase | Scope |
|---|---|
| 0–1 | Foundations, RAG pipeline |
| 2–4 | LangGraph skeleton — planner / web researcher / knowledge retriever / evidence verifier / report generator nodes |
| 5 | Human-in-the-loop review via `interrupt()` + Postgres checkpointer |
| 6 | Standalone Research MCP Server + MCP client loader; wired into `knowledge_retriever_node` (opt-in) |
| — | Follow-up fixes: retry loop routed through `gather_more_evidence`; MCP server bearer-token auth for `streamable-http`; `knowledge_retriever_node` made async |
| 7 | FastAPI layer, SSE streaming, structured logging, job/report persistence, `.ainvoke()` fix for the async nodes |
| 8 | **Not built** — eval golden dataset expansion |
| 9 | Next.js frontend; backend performance pass (batched/concurrent verification, concurrent web fetches, concurrent KB searches, per-key Groq throttle fix, `list_jobs` endpoint, CORS fix); report length/structure rewrite; server-side PDF export |

## Open items

These are flagged as genuinely unverified, not silently assumed:

- **Checkpointer async support.** `agent/checkpointer.py` uses the sync `PostgresSaver`, but the graph requires `.astream()`/`.ainvoke()` since Phase 6's async nodes. This should work via LangGraph's default async-wraps-sync-in-executor behavior, but the pinned `langgraph-checkpoint-postgres` version's actual behavior hasn't been confirmed. **Run `POST /research/stream` once against real Postgres before trusting this in production** — swap to `langgraph.checkpoint.postgres.aio.AsyncPostgresSaver` if `aput`/`aget_tuple` raise `NotImplementedError`.
- **`create_report`'s return shape through `langchain-mcp-adapters`** is handled defensively (dict / object / JSON-string, with a DB-lookup fallback) but not confirmed against the actually-installed adapter version.
- **SSE reconnection** covers the review-pause case (see above) but not a mid-stream client disconnect — the graph keeps running server-side regardless; there's no way to re-attach to the original stream's node-by-node events, only to poll `GET /research/{job_id}` afterward.
- **Structured logging's `duration_ms`** is a superstep timing, not a true per-node duration — during the initial concurrent fan-out, the logged duration is closer to the max of the two branches than either individually.
- **`evidence_verifier._best_source_for_claim`** still uses a token-overlap heuristic, not real per-claim retrieval — revisit once eval numbers (Phase 8) are trustworthy enough to judge it against.
- **Claim deduplication.** Claims re-extracted on a retry pass duplicate earlier claims (`claims` uses an additive reducer, no dedup). Currently harmless since `report_generator` reads `evidence`, not `claims`, directly — but `persist_claims_and_evidence` (API layer) only persists claims/evidence from the *first* interrupt, so a `revise` loop's genuinely new claims on a later pass are not persisted.
- **Report generator token cap.** The Phase 9 prompt rewrite targets longer output (~120–180 words per supported claim); whether `config.py`/model client `max_tokens` settings could truncate this hasn't been checked.