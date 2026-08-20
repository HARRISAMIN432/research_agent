"""
Phase 0 convenience script: create the pgvector extension and all tables
directly from db/models.py. Fine for local dev bring-up; once Alembic
migrations exist (Phase 2+), use `alembic upgrade head` instead and treat
this file as a reference, not the source of truth.
"""
from app.db.models import Base
from app.db.session import engine, ensure_pgvector_extension


def bootstrap() -> None:
    ensure_pgvector_extension()
    Base.metadata.create_all(engine)
    print("pgvector extension ensured, tables created.")


if __name__ == "__main__":
    bootstrap()
