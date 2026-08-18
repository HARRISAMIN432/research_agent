"""Pydantic input/output schemas for every MCP tool. No tool returns a raw dict."""
from pydantic import BaseModel


class SearchDocumentsInput(BaseModel):
    query: str
    top_k: int = 6
    category: str | None = None  # company_docs | technical_docs | papers | notes


class SearchDocumentsResultItem(BaseModel):
    chunk_id: str
    document_id: str
    source_path: str
    category: str
    content: str
    distance: float


class SearchDocumentsOutput(BaseModel):
    results: list[SearchDocumentsResultItem]


class RetrieveDocumentInput(BaseModel):
    document_id: str


class RetrieveDocumentOutput(BaseModel):
    document_id: str
    source_path: str
    category: str
    title: str
    full_text: str  # chunks re-joined in order


class SearchNotesInput(BaseModel):
    query: str
    top_k: int = 6


class SearchNotesOutput(BaseModel):
    results: list[SearchDocumentsResultItem]


class SaveResearchInput(BaseModel):
    job_id: str
    subtask_id: str
    source: str
    title: str = ""
    content: str


class SaveResearchOutput(BaseModel):
    saved: bool
    finding_ref: str  # opaque reference, currently f"{job_id}:{source}"


class CreateReportInput(BaseModel):
    job_id: str
    content: str
    is_final: bool = False


class CreateReportOutput(BaseModel):
    report_id: str
    version: int


class GetSourceMetadataInput(BaseModel):
    source: str  # URL or document_id


class GetSourceMetadataOutput(BaseModel):
    source: str
    kind: str  # "web" | "document"
    title: str | None = None
    category: str | None = None
    found: bool
