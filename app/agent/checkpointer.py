"""
Postgres-backed checkpointer so interrupt()'d graphs (human review) survive
process restarts — a review can sit for hours/days without holding a
process open, which is the actual reason this project uses LangGraph instead
of a plain function pipeline.

`get_checkpointer()` is a context manager because langgraph's Postgres saver
manages its own connection pool — don't hold one open longer than a request.
"""
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver

from config import settings


@contextmanager
def get_checkpointer():
    # psycopg-style DSN, not the SQLAlchemy "postgresql+psycopg://" form settings.database_url uses
    dsn = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
    with PostgresSaver.from_conn_string(dsn) as saver:
        yield saver


def setup_checkpointer_tables() -> None:
    """Run once (idempotent) to create langgraph's checkpoint tables. Separate
    from db/bootstrap.py because these tables are langgraph-owned, not part of
    db/models.py's application schema."""
    with get_checkpointer() as saver:
        saver.setup()
