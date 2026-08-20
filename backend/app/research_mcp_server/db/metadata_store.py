"""
Relational (non-vector) persistence for the MCP server: findings, reports,
and source metadata lookups. Vector search stays in vector_store.py — this
file never touches Chunk/embedding columns directly.
"""
import uuid

from sqlalchemy import select

from app.db.models import Document, Report, ResearchFinding, ResearchJob
from app.db.session import get_session


def save_research(job_id: str, subtask_id: str, source: str, content: str, title: str = "") -> str:
    with get_session() as session:
        job = session.get(ResearchJob, uuid.UUID(job_id))
        if job is None:
            raise ValueError(f"No ResearchJob with id {job_id}")

        finding = ResearchFinding(
            job_id=job.id, subtask_id=subtask_id, source=source, title=title, content=content
        )
        session.add(finding)
        session.flush()
        return f"{job_id}:{finding.id}"


def create_report(job_id: str, content: str, is_final: bool = False) -> tuple[str, int]:
    with get_session() as session:
        job = session.get(ResearchJob, uuid.UUID(job_id))
        if job is None:
            raise ValueError(f"No ResearchJob with id {job_id}")

        existing_versions = session.execute(
            select(Report.version).where(Report.job_id == job.id)
        ).scalars().all()
        next_version = (max(existing_versions) + 1) if existing_versions else 1

        report = Report(job_id=job.id, version=next_version, content=content, is_final=is_final)
        session.add(report)
        session.flush()
        return str(report.id), next_version


def get_source_metadata(source: str) -> dict:
    """source is either a document_id (UUID string) for a KB document, or a
    URL for a web finding. Web findings have no separate metadata store beyond
    what's already in ResearchFinding — this only distinguishes kind + existence."""
    with get_session() as session:
        document = session.get(Document, source) if _looks_like_uuid(source) else None
        if document is not None:
            return {
                "source": source,
                "kind": "document",
                "title": document.title,
                "category": document.category,
                "found": True,
            }

        finding_exists = session.execute(
            select(ResearchFinding.id).where(ResearchFinding.source == source).limit(1)
        ).first()
        return {
            "source": source,
            "kind": "web",
            "title": None,
            "category": None,
            "found": finding_exists is not None,
        }


def _looks_like_uuid(value: str) -> bool:
    import uuid

    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False