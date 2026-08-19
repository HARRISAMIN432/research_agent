"""
Direct DB access for db.models rows the API layer owns: ResearchJob,
Claim, Evidence, ReviewDecision. Report rows are created via the MCP
`create_report` tool (api/mcp_tools.py) rather than here, per the project's
own rule that MCP tools are the source of truth for persistence the
Research MCP Server owns.

This module is allowed direct `db/session.py` access because it's the API
layer, not `agent/nodes/` — the "no direct DB access" rule in
agent/CLAUDE.md scopes to node functions, not the API.
"""
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.db.models import Claim, Evidence, ResearchJob, Report, ReviewDecision
from app.db.session import get_session

logger = logging.getLogger("api.jobs")


def create_job(query: str) -> ResearchJob:
    with get_session() as session:
        job = ResearchJob(query=query, status="planning")
        session.add(job)
        session.flush()  # populate job.id before we leave the session
        session.refresh(job)
        # Detach the fields we need as plain values — the ORM object itself
        # becomes unusable once the session closes at the end of this `with`.
        job_id, status, created_at, updated_at = job.id, job.status, job.created_at, job.updated_at
    return _JobRef(id=job_id, status=status, query=query, created_at=created_at, updated_at=updated_at)


class _JobRef:
    """Plain-value stand-in for a detached ResearchJob row, so callers don't
    touch an ORM object outside its session (which would raise
    DetachedInstanceError on lazy attribute access)."""

    def __init__(self, id: uuid.UUID, status: str, query: str, created_at: datetime, updated_at: datetime | None = None):
        self.id = id
        self.status = status
        self.query = query
        self.created_at = created_at
        self.updated_at = updated_at or created_at


def update_job_status(job_id: str, status: str) -> None:
    with get_session() as session:
        job = session.get(ResearchJob, uuid.UUID(job_id))
        if job is None:
            raise ValueError(f"no ResearchJob with id={job_id}")
        job.status = status
        job.updated_at = datetime.now(timezone.utc)


def get_job(job_id: str) -> _JobRef | None:
    with get_session() as session:
        job = session.get(ResearchJob, uuid.UUID(job_id))
        if job is None:
            return None
        return _JobRef(
            id=job.id, status=job.status, query=job.query, created_at=job.created_at, updated_at=job.updated_at
        )


def get_latest_report_id(job_id: str) -> str | None:
    """Used by the /review endpoint to attach a ReviewDecision to the most
    recent report version without requiring the client to carry a report_id
    across requests (the SSE stream from /research/stream doesn't return one
    to the client explicitly — see api/routes.py)."""
    with get_session() as session:
        stmt = (
            select(Report)
            .where(Report.job_id == uuid.UUID(job_id))
            .order_by(Report.version.desc())
            .limit(1)
        )
        report = session.execute(stmt).scalar_one_or_none()
        return str(report.id) if report else None


def record_review_decision(job_id: str, report_id: str, action: str, notes: str | None) -> None:
    with get_session() as session:
        session.add(
            ReviewDecision(
                job_id=uuid.UUID(job_id),
                report_id=uuid.UUID(report_id),
                action=action,
                notes=notes,
            )
        )


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """state pulled off a LangGraph checkpointer snapshot should hold real
    agent.schemas.Claim/Evidence pydantic instances (that's what the node
    functions put in state), but depending on the configured checkpoint
    serializer it's possible to get plain dicts back instead. Handle both
    rather than assuming."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def persist_claims_and_evidence(job_id: str, claims: list, evidence: list) -> None:
    """Mirrors ResearchState's claims/evidence (agent.schemas.Claim/Evidence,
    the in-flight pydantic forms) into db.models.Claim/Evidence (the
    persisted rows), confirmed against the field names in agent/schemas.py:
        Claim(id, subtask_id, text)
        Evidence(claim_id, claim, source, quote, confidence, supports_claim)

    agent.schemas.Claim.id is an LLM/graph-assigned string (e.g. "c1"), not
    a UUID, and it's NOT the same as db.models.Claim.id (an auto-generated
    UUID primary key). This function keeps a local id -> db-UUID map for the
    single call so Evidence rows can point at the right Claim row via a real
    foreign key.

    Known limitation, inherited from agent/CLAUDE.md's own flagged gap:
    "Claims re-extracted on a retry pass duplicate earlier claims (`claims`
    uses an additive reducer, no dedup)." This function does not dedup
    either — call it once per job (api/routes.py calls it only at the first
    `awaiting_review` interrupt, not again on subsequent /review calls) to
    avoid writing duplicate Claim/Evidence rows for the same job. If a
    "revise" loop produces genuinely new claims on a second pass, those
    won't be persisted here — flagging rather than silently
    double-inserting the first pass's claims alongside them.
    """
    with get_session() as session:
        external_to_db_id: dict[str, uuid.UUID] = {}

        for c in claims:
            external_id = _field(c, "id")
            text = _field(c, "text", "")
            if external_id in external_to_db_id:
                continue  # defensive: shouldn't happen within one persist call, but don't double-insert if it does
            row = Claim(job_id=uuid.UUID(job_id), text=text)
            session.add(row)
            session.flush()  # populate row.id
            if external_id is not None:
                external_to_db_id[external_id] = row.id

        for e in evidence:
            claim_external_id = _field(e, "claim_id")
            db_claim_id = external_to_db_id.get(claim_external_id)
            if db_claim_id is None:
                # Evidence references a claim id we didn't see in `claims`
                # (possible per the dedup limitation above, or if this
                # function is ever called with a partial claims list).
                # Don't drop the evidence silently — create a fallback Claim
                # row from the evidence's own `claim` text field so the FK
                # is still valid, and log it so it's visible this happened.
                logger.warning(
                    "Evidence references unknown claim_id %r for job %s; creating a fallback Claim row",
                    claim_external_id,
                    job_id,
                )
                fallback = Claim(job_id=uuid.UUID(job_id), text=_field(e, "claim", ""))
                session.add(fallback)
                session.flush()
                db_claim_id = fallback.id
                if claim_external_id is not None:
                    external_to_db_id[claim_external_id] = db_claim_id

            session.add(
                Evidence(
                    claim_id=db_claim_id,
                    source=_field(e, "source", ""),
                    quote=_field(e, "quote", ""),
                    confidence=_field(e, "confidence", 0.0),
                    supports_claim=_field(e, "supports_claim", False),
                )
            )