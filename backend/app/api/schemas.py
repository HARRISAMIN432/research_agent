"""
API-layer Pydantic models. Deliberately separate from agent/schemas.py
(in-flight graph state types) and research_mcp_server/schemas.py (MCP tool
I/O) — this module is the HTTP contract only, so the other two can change
shape without breaking the wire format, and vice versa.
"""
from typing import Literal

from pydantic import BaseModel, Field


class StartResearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)


class StartResearchAccepted(BaseModel):
    job_id: str
    thread_id: str  # == job_id in this design, see api/main.py module docstring
    stream_url: str


class ReviewRequest(BaseModel):
    action: Literal["approved", "revise", "rejected"]
    notes: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    query: str
    created_at: str
    updated_at: str
    
class JobListItem(BaseModel):
    job_id: str
    status: str
    query: str
    created_at: str
    updated_at: str
 
 
class JobListResponse(BaseModel):
    jobs: list[JobListItem]


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None