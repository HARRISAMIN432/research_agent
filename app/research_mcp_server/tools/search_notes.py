"""search_notes is search_documents pinned to category='notes' — kept as a
separate tool because it's a distinct concept to the agent/LLM (personal
notes vs. general knowledge base), not because the implementation differs."""
from app.research_mcp_server.db.vector_store import search_documents as _search
from app.research_mcp_server.schemas import (
    SearchDocumentsResultItem,
    SearchNotesInput,
    SearchNotesOutput,
)


def search_notes(input: SearchNotesInput) -> SearchNotesOutput:
    results = _search(input.query, top_k=input.top_k, category="notes")
    return SearchNotesOutput(
        results=[
            SearchDocumentsResultItem(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                source_path=r.source_path,
                category=r.category,
                content=r.content,
                distance=r.distance,
            )
            for r in results
        ]
    )
