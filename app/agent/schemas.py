"""
Structured types passed through ResearchState. Keep these in sync with
db/models.py where they mirror a table (Evidence in particular) — the DB
model is the persisted form, these are the in-flight form used by the graph.
"""
from pydantic import BaseModel, Field


class SubTask(BaseModel):
    id: str
    description: str
    kind: str = Field(description="'web' | 'kb' | 'both' — which source(s) this sub-task needs")


class RawFinding(BaseModel):
    subtask_id: str
    source: str  # URL
    title: str = ""
    content: str


class RetrievedDoc(BaseModel):
    subtask_id: str
    source_path: str
    content: str
    distance: float


class Claim(BaseModel):
    id: str
    subtask_id: str
    text: str


class Evidence(BaseModel):
    claim_id: str
    claim: str
    source: str
    quote: str
    confidence: float = Field(ge=0.0, le=1.0)
    supports_claim: bool
