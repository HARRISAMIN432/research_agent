"""
Postgres-backed checkpointer so interrupt()'d graphs (human review) survive
process restarts — a review can sit for hours/days without holding a
process open, which is the actual reason this project uses LangGraph instead
of a plain function pipeline.

PATCHED (Phase 7 completeness pass): added get_async_checkpointer(), backed
by AsyncPostgresSaver, alongside the original sync get_checkpointer().

Why this was needed, not just theoretical: since knowledge_retriever_node
and gather_more_evidence_node became async (Phase 6 MCP wiring), any caller
driving the graph must use .ainvoke()/.astream() — but the original
get_checkpointer() only gave a sync PostgresSaver. LangGraph's own docs are
explicit that PostgresSaver and AsyncPostgresSaver are separate
implementations for separate use cases ("Use PostgresSaver for synchronous
code or AsyncPostgresSaver for async applications" — reference.langchain.com),
not one falling back to the other. Using the sync saver inside an async
call path risks blocking the event loop on every checkpoint write at best,
and isn't guaranteed to implement the async methods (aput/aget_tuple/etc.)
at all. This was flagged as unverified in Phase 7's notes; verified now,
fixed by adding a real async saver rather than continuing to assume the
sync one works.

get_checkpointer() is kept as-is (unused by the async call paths now, but
harmless — e.g. `setup_checkpointer_tables()` below still uses it, since
.setup() is a one-time sync operation that doesn't need to be in the async
hot path).
"""
from contextlib import asynccontextmanager, contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import settings


def _dsn() -> str:
    # psycopg-style DSN, not the SQLAlchemy "postgresql+psycopg://" form settings.database_url uses
    return settings.database_url.replace("postgresql+psycopg://", "postgresql://")


@contextmanager
def get_checkpointer():
    with PostgresSaver.from_conn_string(_dsn()) as saver:
        yield saver


@asynccontextmanager
async def get_async_checkpointer():
    """Use this for any graph driven with .ainvoke()/.astream() — i.e.
    everywhere the graph has async nodes, which as of Phase 6 is always
    (knowledge_retriever_node is unconditionally async now, tools=None or
    not). api/routes.py and the patched agent/run_review.py both use this."""
    async with AsyncPostgresSaver.from_conn_string(_dsn()) as saver:
        yield saver


def setup_checkpointer_tables() -> None:
    """Run once (idempotent) to create langgraph's checkpoint tables. Separate
    from db/bootstrap.py because these tables are langgraph-owned, not part of
    db/models.py's application schema.

    Uses the sync saver deliberately — this is a one-time setup call, not
    part of any async request path, so there's no event-loop-blocking
    concern here. If you'd rather run this from inside an async context,
    AsyncPostgresSaver has the equivalent .asetup()."""
    with get_checkpointer() as saver:
        saver.setup()